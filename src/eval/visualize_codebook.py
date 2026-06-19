"""t-SNE 기반 personality codebook 시각화 평가 도구.

학습된 `PersonalityEncoder` checkpoint 와 (선택) `participants.csv` 를 입력으로
받아 codebook 의 의미적 구조를 2D 로 투영한다. 산출물:

- ``codebook_only.png``     : K 개 code 점만 t-SNE 로 투영한 그림. 점 크기는
  epoch usage, 색은 Openness raw centroid, 점 옆에 ``code_id: 라벨`` 표기.
- ``codebook_with_data.png``: 표준화된 valid Big Five 의 encoder latent 와
  codebook 을 같은 t-SNE 좌표계로 동시 투영해 sample-to-code 분포를 본다.
- ``per_trait_<E|A|C|N|O>.png``: 동일 sample 투영 위에 raw trait 점수로 색칠.
- ``codebook_table.csv``    : raw `[1, 5]` centroid + usage 표 (`docs/personality_vq.md`
  §9 의 codebook_table 형식).
- ``tsne_summary.json``     : 산출물 목록과 active code / usage 요약.

사용 예::

    pixi run python -m eval.visualize_codebook \\
        --checkpoint checkpoints/personality_vq/best.pt \\
        --participants data/participants.csv \\
        --preprocessor artifacts/personality_vq/preprocessor.pkl \\
        --output_dir reports/personality_vq/tsne
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import torch
from sklearn.manifold import TSNE

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from models.personality_vq import (  # noqa: E402
    PersonalityContinuousConfig,
    PersonalityEncoder,
    PersonalityVQConfig,
)

TRAIT_COLUMNS: tuple[str, ...] = (
    "extraversion_raw",
    "agreeableness_raw",
    "conscientiousness_raw",
    "neuroticism_raw",
    "openness_raw",
)
TRAIT_SHORT: tuple[str, ...] = ("E", "A", "C", "N", "O")


@dataclass
class CodebookSnapshot:
    """학습 후 시각화에 필요한 텐서들을 모아놓은 read-only snapshot.

    Attributes:
        codebook: codebook entry. shape ``[K, code_dim]``.
        raw_centroids: raw `[1, 5]` 공간에서의 centroid. shape ``[K, 5]``.
        usage: epoch 누적 usage. shape ``[K]``. 없으면 0 벡터.
        trait_order: trait 순서.
        sample_latents: encoder 출력. shape ``[N, code_dim]`` 또는 None.
        sample_indices: 각 sample 의 양자화된 code id. shape ``[N]`` 또는 None.
        sample_raw: raw Big Five. shape ``[N, 5]`` 또는 None.
    """

    codebook: np.ndarray
    raw_centroids: np.ndarray
    usage: np.ndarray
    trait_order: tuple[str, ...]
    sample_latents: np.ndarray | None = None
    sample_indices: np.ndarray | None = None
    sample_raw: np.ndarray | None = None

    @property
    def num_codes(self) -> int:
        return int(self.codebook.shape[0])


def _load_valid_big5(csv_path: Path) -> np.ndarray:
    """`participants.csv` 에서 Undisclosed 를 제외한 valid Big Five 를 읽는다.

    Args:
        csv_path: participants.csv 경로.

    Returns:
        shape ``[N, 5]`` float32 배열. trait 순서는 E, A, C, N, O.
    """
    df = pd.read_csv(csv_path)
    df = df[df["extraversion_raw"] != "Undisclosed"].copy()
    for c in TRAIT_COLUMNS:
        df[c] = df[c].astype(float)
    return df[list(TRAIT_COLUMNS)].to_numpy(dtype=np.float32)


def _short_label(centroid: np.ndarray) -> str:
    """Trait centroid 에서 사람이 읽기 쉬운 짧은 라벨을 만든다.

    `>=4.0` 이면 ``trait+``, `<=2.5` 이면 ``trait-`` 로 표기하고 모두 중간 영역이면
    ``neutral`` 을 반환한다.
    """
    parts = []
    for c, name in zip(centroid, TRAIT_SHORT):
        if c >= 4.0:
            parts.append(f"{name}+")
        elif c <= 2.5:
            parts.append(f"{name}-")
    return "/".join(parts) if parts else "neutral"


def _coerce_numpy(value: object) -> np.ndarray | None:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def build_snapshot(
    checkpoint_path: Path,
    participants_csv: Path | None = None,
    preprocessor_path: Path | None = None,
    device: str = "cpu",
) -> CodebookSnapshot:
    """Checkpoint + 데이터로부터 시각화에 필요한 정보를 모은다.

    Args:
        checkpoint_path: `PersonalityEncoder` state_dict 와 부수 정보를 담은 ``.pt``.
        participants_csv: 선택. 주어지면 sample latent 도 함께 인코딩한다.
        preprocessor_path: 선택. raw Big Five 를 학습 시 변환으로 정규화하는 데 쓴다.
            없으면 sample latent 인코딩은 건너뛰고 codebook-only 시각화만 만든다.
        device: torch device 문자열.

    Returns:
        `CodebookSnapshot` 인스턴스.
    """
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = ckpt.get("model", ckpt)
    config = ckpt.get("config", {})

    vq_cfg = PersonalityVQConfig(**config.get("vq", {}))
    res_cfg = PersonalityContinuousConfig(**config.get("residual", {}))
    encoder = PersonalityEncoder(vq_cfg, res_cfg).to(device)
    encoder.load_state_dict(state_dict, strict=False)
    encoder.eval()

    codebook = encoder.vq.codebook.detach().cpu().numpy()

    raw_centroids = _coerce_numpy(ckpt.get("codebook_inverse_raw"))
    if raw_centroids is None:
        # decoder + (선택) preprocessor.inverse_transform 로 raw 복원.
        with torch.no_grad():
            recon = encoder.vq.decoder(
                torch.from_numpy(codebook).to(device)
            ).cpu().numpy()
        if preprocessor_path is not None:
            pp = joblib.load(preprocessor_path)
            if hasattr(pp, "inverse_transform"):
                recon = pp.inverse_transform(recon)
        raw_centroids = np.clip(recon, 1.0, 5.0)

    usage = _coerce_numpy(ckpt.get("code_usage"))
    if usage is None:
        usage = np.zeros(codebook.shape[0], dtype=np.float32)

    trait_order = tuple(ckpt.get("trait_order", TRAIT_SHORT))

    sample_latents: np.ndarray | None = None
    sample_indices: np.ndarray | None = None
    sample_raw: np.ndarray | None = None
    if participants_csv is not None and preprocessor_path is not None:
        raw = _load_valid_big5(Path(participants_csv))
        pp = joblib.load(preprocessor_path)
        transformed = pp.transform(raw).astype(np.float32)
        with torch.no_grad():
            x = torch.from_numpy(transformed).to(device)
            sample_latents = encoder.vq.encoder(x).cpu().numpy()
            sample_indices = encoder.encode_indices(x).cpu().numpy()
        sample_raw = raw

    return CodebookSnapshot(
        codebook=codebook.astype(np.float32),
        raw_centroids=np.asarray(raw_centroids, dtype=np.float32),
        usage=np.asarray(usage, dtype=np.float32),
        trait_order=trait_order,
        sample_latents=sample_latents,
        sample_indices=sample_indices,
        sample_raw=sample_raw,
    )


def run_tsne(
    points: np.ndarray, perplexity: float = 5.0, seed: int = 42
) -> np.ndarray:
    """t-SNE 2D 투영. perplexity 가 sample 수에 비해 너무 크면 자동으로 조정한다.

    Args:
        points: ``[N, D]`` 입력.
        perplexity: 희망 perplexity.
        seed: random seed.

    Returns:
        ``[N, 2]`` 투영 결과.
    """
    n = points.shape[0]
    perp = min(perplexity, max(2.0, (n - 1) / 3.0))
    tsne = TSNE(
        n_components=2,
        perplexity=perp,
        random_state=seed,
        init="pca",
        learning_rate="auto",
    )
    return tsne.fit_transform(points)


def plot_codebook_only(
    snapshot: CodebookSnapshot, embedding: np.ndarray, out_path: Path
) -> None:
    """K 개 code 점만 t-SNE 좌표계에 그린다. 점 크기 = usage, 색 = Openness centroid."""
    fig, ax = plt.subplots(figsize=(9, 8))
    usage = snapshot.usage
    sizes = 60.0 + 600.0 * (usage / (float(usage.max()) + 1e-8))
    colors = snapshot.raw_centroids[:, 4]
    sc = ax.scatter(
        embedding[:, 0],
        embedding[:, 1],
        s=sizes,
        c=colors,
        cmap="viridis",
        edgecolors="black",
        linewidths=0.8,
        alpha=0.85,
        vmin=1.0,
        vmax=5.0,
    )
    for i, (x, y) in enumerate(embedding):
        label = f"{i}: {_short_label(snapshot.raw_centroids[i])}"
        ax.annotate(
            label,
            (x, y),
            fontsize=7,
            xytext=(4, 4),
            textcoords="offset points",
        )
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("Openness centroid (raw [1, 5])")
    ax.set_title(
        f"Personality codebook t-SNE (K={snapshot.num_codes}); size ∝ usage"
    )
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_joint(
    snapshot: CodebookSnapshot,
    code_emb: np.ndarray,
    sample_emb: np.ndarray,
    out_path: Path,
) -> None:
    """encoder latent + codebook 을 동시 투영해 sample-to-code 분포를 본다."""
    if snapshot.sample_indices is None:
        raise ValueError("plot_joint requires sample_indices in snapshot")
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(
        sample_emb[:, 0],
        sample_emb[:, 1],
        s=8,
        c=snapshot.sample_indices,
        cmap="tab20",
        alpha=0.55,
        linewidths=0,
    )
    ax.scatter(
        code_emb[:, 0],
        code_emb[:, 1],
        s=160,
        c="black",
        marker="X",
        edgecolors="white",
        linewidths=1.2,
        label="codebook entries",
    )
    for i, (x, y) in enumerate(code_emb):
        ax.annotate(
            str(i),
            (x, y),
            fontsize=8,
            color="white",
            ha="center",
            va="center",
            fontweight="bold",
        )
    ax.set_title("Joint t-SNE: encoder latents (colored by code id) + codebook")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_per_code_trait_dist(
    snapshot: CodebookSnapshot, out_path: Path
) -> None:
    """code 별 raw trait 분포를 boxplot 5단(rows × K) 그리드로 그린다.

    §B 의 within-code 단봉성 확인용 시각화. 각 row 가 하나의 trait (E/A/C/N/O)
    이고, 가로축은 code id, 박스는 그 code 에 할당된 sample 의 raw 값 분포.
    회색 점선은 전체 평균 reference line.

    Args:
        snapshot: ``build_snapshot`` 의 반환값. ``sample_raw``, ``sample_indices``
            가 모두 채워져 있어야 한다.
        out_path: 출력 PNG 경로.
    """
    if snapshot.sample_raw is None or snapshot.sample_indices is None:
        raise ValueError(
            "plot_per_code_trait_dist needs both sample_raw and sample_indices"
        )
    K = snapshot.num_codes
    fig, axes = plt.subplots(
        5, 1, figsize=(max(8, K * 0.4), 12), sharex=True
    )
    for i, name in enumerate(TRAIT_SHORT):
        groups = [
            snapshot.sample_raw[snapshot.sample_indices == k, i]
            for k in range(K)
        ]
        # boxplot 은 빈 그룹을 받으면 에러를 내므로 dummy 로 채우고 추후 가린다.
        positions = list(range(K))
        bp_data = [g if len(g) > 0 else np.array([np.nan]) for g in groups]
        axes[i].boxplot(
            bp_data,
            positions=positions,
            showfliers=False,
            widths=0.7,
            patch_artist=True,
            boxprops=dict(facecolor="#cfe2f3", edgecolor="black", linewidth=0.5),
            medianprops=dict(color="red", linewidth=1.0),
            whiskerprops=dict(linewidth=0.5),
            capprops=dict(linewidth=0.5),
        )
        axes[i].axhline(
            float(snapshot.sample_raw[:, i].mean()),
            color="gray",
            linestyle="--",
            linewidth=0.6,
        )
        axes[i].set_ylim(1.0, 5.0)
        axes[i].set_ylabel(name)
    axes[-1].set_xlabel("code id")
    axes[-1].set_xticks(range(0, K, max(1, K // 16)))
    fig.suptitle("Per-code raw trait distribution (boxplot per code)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_per_trait(
    snapshot: CodebookSnapshot, sample_emb: np.ndarray, out_dir: Path
) -> None:
    """sample 투영 위에 raw trait 점수로 색칠한 그림 5장을 저장한다."""
    if snapshot.sample_raw is None:
        raise ValueError("plot_per_trait requires sample_raw in snapshot")
    for i, name in enumerate(TRAIT_SHORT):
        fig, ax = plt.subplots(figsize=(8, 7))
        sc = ax.scatter(
            sample_emb[:, 0],
            sample_emb[:, 1],
            s=8,
            c=snapshot.sample_raw[:, i],
            cmap="coolwarm",
            alpha=0.7,
            linewidths=0,
            vmin=1.0,
            vmax=5.0,
        )
        cbar = plt.colorbar(sc, ax=ax)
        cbar.set_label(f"{name} raw")
        ax.set_title(f"Encoder latents colored by raw {name}")
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")
        fig.tight_layout()
        fig.savefig(out_dir / f"per_trait_{name}.png", dpi=150)
        plt.close(fig)


def write_codebook_table(
    snapshot: CodebookSnapshot, out_path: Path
) -> pd.DataFrame:
    """raw centroid + usage + 짧은 라벨을 CSV 로 저장하고 DataFrame 을 반환한다."""
    total = float(snapshot.usage.sum()) or 1.0
    rows = []
    for k in range(snapshot.num_codes):
        c = snapshot.raw_centroids[k]
        rows.append(
            {
                "code_id": k,
                **{
                    name: round(float(c[i]), 3)
                    for i, name in enumerate(TRAIT_SHORT)
                },
                "usage": float(snapshot.usage[k]),
                "usage_ratio": float(snapshot.usage[k] / total),
                "short_label": _short_label(c),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    return df


def visualize(
    checkpoint: Path,
    output_dir: Path,
    participants: Path | None = None,
    preprocessor: Path | None = None,
    code_perplexity: float = 5.0,
    joint_perplexity: float = 30.0,
    seed: int = 42,
    device: str = "cpu",
) -> dict[str, object]:
    """전체 시각화 파이프라인을 실행하고 산출물 요약을 반환한다.

    Args:
        checkpoint: PersonalityEncoder checkpoint 경로.
        output_dir: 산출물 저장 디렉터리. 없으면 생성한다.
        participants: 선택. valid sample latent 시각화용 raw CSV.
        preprocessor: 선택. raw → transformed 변환 객체 경로 (joblib).
        code_perplexity: codebook-only t-SNE 의 perplexity.
        joint_perplexity: joint t-SNE 의 perplexity.
        seed: random seed.
        device: torch device.

    Returns:
        산출물 목록과 active code / usage 요약을 담은 dict.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    snapshot = build_snapshot(
        checkpoint_path=Path(checkpoint),
        participants_csv=Path(participants) if participants else None,
        preprocessor_path=Path(preprocessor) if preprocessor else None,
        device=device,
    )

    code_emb = run_tsne(
        snapshot.codebook, perplexity=code_perplexity, seed=seed
    )
    plot_codebook_only(snapshot, code_emb, output_dir / "codebook_only.png")

    if snapshot.sample_latents is not None:
        joint = np.concatenate(
            [snapshot.sample_latents, snapshot.codebook], axis=0
        )
        emb = run_tsne(joint, perplexity=joint_perplexity, seed=seed)
        n_samples = snapshot.sample_latents.shape[0]
        sample_emb = emb[:n_samples]
        full_code_emb = emb[n_samples:]
        plot_joint(
            snapshot,
            full_code_emb,
            sample_emb,
            output_dir / "codebook_with_data.png",
        )
        plot_per_trait(snapshot, sample_emb, output_dir)
        plot_per_code_trait_dist(
            snapshot, output_dir / "per_code_trait_dist.png"
        )

    write_codebook_table(snapshot, output_dir / "codebook_table.csv")

    total_usage = float(snapshot.usage.sum()) or 1.0
    summary: dict[str, object] = {
        "num_codes": snapshot.num_codes,
        "active_codes": int((snapshot.usage > 0).sum()),
        "active_ratio": float((snapshot.usage > 0).sum() / snapshot.num_codes),
        "min_usage_ratio": float(snapshot.usage.min() / total_usage),
        "max_usage_ratio": float(snapshot.usage.max() / total_usage),
        "had_samples": snapshot.sample_latents is not None,
        "outputs": sorted(p.name for p in output_dir.iterdir()),
    }
    (output_dir / "tsne_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="t-SNE visualization of a trained personality codebook."
    )
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--participants", default=None)
    p.add_argument("--preprocessor", default=None)
    p.add_argument("--output_dir", default="reports/personality_vq/tsne")
    p.add_argument("--code_perplexity", type=float, default=5.0)
    p.add_argument("--joint_perplexity", type=float, default=30.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cpu")
    return p.parse_args()


if __name__ == "__main__":
    ns = _parse_args()
    visualize(
        checkpoint=Path(ns.checkpoint),
        output_dir=Path(ns.output_dir),
        participants=Path(ns.participants) if ns.participants else None,
        preprocessor=Path(ns.preprocessor) if ns.preprocessor else None,
        code_perplexity=ns.code_perplexity,
        joint_perplexity=ns.joint_perplexity,
        seed=ns.seed,
        device=ns.device,
    )
