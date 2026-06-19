"""Stability tests — noise robustness + seed-pair comparison.

§A-4 안정성 지표 두 가지를 측정한다.

- **noise robustness**: 입력 표준화 점수에 ``σ`` 의 Gaussian noise 를 주입했을 때
  sample 의 code 가 얼마나 자주 바뀌는지 ``n_trials`` 회 평균을 본다. 작은 σ
  (0.02–0.05) 에서 변화율이 5% 이하여야 안정적이라고 본다.
- **seed-pair 비교**: 서로 다른 random seed 로 학습한 두 checkpoint 의 sample
  assignment 를 비교해 ARI 와 NMI 를 잰다. 두 codebook 의 raw centroid 도
  Hungarian matching 으로 정렬한 뒤 Spearman 상관을 본다.

사용 예::

    pixi run python -m eval.stability \\
        --checkpoint checkpoints/personality_vq/best.pt \\
        --participants data/participants.csv \\
        --preprocessor artifacts/personality_vq/preprocessor.pkl \\
        --output_dir reports/personality_vq/stability \\
        --second_checkpoint checkpoints/personality_vq_seed43/best.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from datasets.personality_dataset import TRAIT_COLUMNS, load_valid_frame
from eval.info_metrics import load_encoder_from_checkpoint


def _encode_to_indices(
    encoder, transformed: np.ndarray, device: str = "cpu"
) -> np.ndarray:
    """표준화된 입력을 encoder 의 code index 로 변환한다."""
    with torch.no_grad():
        x = torch.from_numpy(transformed.astype(np.float32)).to(device)
        idx = encoder.encode_indices(x).cpu().numpy()
    return idx


def noise_robustness(
    checkpoint: Path,
    participants: Path,
    preprocessor: Path,
    noise_stds: tuple[float, ...] = (0.02, 0.05, 0.1, 0.2),
    n_trials: int = 10,
    seed: int = 42,
    device: str = "cpu",
) -> dict[str, float | int]:
    """각 noise std 마다 code 가 바뀌는 sample 비율을 ``n_trials`` 회 평균한다.

    Args:
        checkpoint: 학습된 PersonalityEncoder.
        participants: raw participants.csv.
        preprocessor: 학습 시 fit 한 transformer (joblib).
        noise_stds: 시험할 노이즈 std 들.
        n_trials: 각 std 에서 평균낼 trial 수.
        seed: random seed.
        device: torch device.

    Returns:
        ``{n_samples, n_trials, switch_ratio_std<S>, switch_ratio_std<S>_std}``.
    """
    encoder, _ = load_encoder_from_checkpoint(checkpoint, device=device)
    pp = joblib.load(preprocessor)
    df = load_valid_frame(participants)
    raw = df[list(TRAIT_COLUMNS)].to_numpy(dtype=np.float32)
    transformed = pp.transform(raw).astype(np.float32)

    base_idx = _encode_to_indices(encoder, transformed, device)
    out: dict[str, float | int] = {
        "n_samples": int(raw.shape[0]),
        "n_trials": int(n_trials),
    }
    rng = np.random.default_rng(seed)
    for std in noise_stds:
        switches = []
        for _ in range(n_trials):
            noisy = transformed + rng.normal(0.0, std, transformed.shape).astype(
                np.float32
            )
            idx = _encode_to_indices(encoder, noisy, device)
            switches.append(float((idx != base_idx).mean()))
        out[f"switch_ratio_std{std}"] = round(float(np.mean(switches)), 4)
        out[f"switch_ratio_std{std}_std"] = round(float(np.std(switches)), 4)
    return out


def _hungarian_match(
    labels_a: np.ndarray, labels_b: np.ndarray, K: int
) -> dict[int, int]:
    """Confusion matrix 위에서 Hungarian 으로 ``a → b`` cluster id 매칭.

    Args:
        labels_a: 첫 번째 모델 sample 별 code id.
        labels_b: 두 번째 모델 sample 별 code id.
        K: codebook 크기.

    Returns:
        ``{a_code: matched_b_code}`` dict.
    """
    M = np.zeros((K, K), dtype=np.int64)
    for a, b in zip(labels_a, labels_b):
        M[a, b] += 1
    row_ind, col_ind = linear_sum_assignment(-M)  # negate to maximize overlap
    return {int(r): int(c) for r, c in zip(row_ind, col_ind)}


def _raw_centroids(
    ckpt: dict[str, Any], encoder, preprocessor
) -> np.ndarray:
    """checkpoint 에서 raw centroid 를 꺼내거나 decoder + inverse 로 복원한다."""
    rc = ckpt.get("codebook_inverse_raw")
    if rc is not None:
        if isinstance(rc, torch.Tensor):
            rc = rc.cpu().numpy()
        return np.asarray(rc, dtype=np.float32)
    with torch.no_grad():
        recon_t = encoder.vq.decoder(encoder.vq.codebook).cpu().numpy()
    return np.clip(
        preprocessor.inverse_transform(recon_t), 1.0, 5.0
    ).astype(np.float32)


def compare_two_seeds(
    checkpoint_a: Path,
    checkpoint_b: Path,
    participants: Path,
    preprocessor: Path,
    device: str = "cpu",
) -> dict[str, float | int | None]:
    """두 checkpoint 의 sample assignment 와 raw centroid 일관성을 측정한다.

    Returns:
        ``{n_samples, K_a, K_b, ari, nmi, centroid_spearman_raw}``.
        K_a != K_b 면 ``centroid_spearman_raw`` 는 ``None``.
    """
    enc_a, ckpt_a = load_encoder_from_checkpoint(checkpoint_a, device=device)
    enc_b, ckpt_b = load_encoder_from_checkpoint(checkpoint_b, device=device)
    pp = joblib.load(preprocessor)
    df = load_valid_frame(participants)
    raw = df[list(TRAIT_COLUMNS)].to_numpy(dtype=np.float32)
    transformed = pp.transform(raw).astype(np.float32)

    idx_a = _encode_to_indices(enc_a, transformed, device)
    idx_b = _encode_to_indices(enc_b, transformed, device)
    K_a, K_b = enc_a.vq.num_codes, enc_b.vq.num_codes

    ari = float(adjusted_rand_score(idx_a, idx_b))
    nmi = float(normalized_mutual_info_score(idx_a, idx_b))

    centroid_spearman: float | None = None
    if K_a == K_b:
        rc_a = _raw_centroids(ckpt_a, enc_a, pp)
        rc_b = _raw_centroids(ckpt_b, enc_b, pp)
        mapping = _hungarian_match(idx_a, idx_b, K_a)
        a_rows: list[np.ndarray] = []
        b_rows: list[np.ndarray] = []
        for a, b in mapping.items():
            a_rows.append(rc_a[a])
            b_rows.append(rc_b[b])
        if a_rows:
            mat_a = np.stack(a_rows).flatten()
            mat_b = np.stack(b_rows).flatten()
            corr, _ = spearmanr(mat_a, mat_b)
            centroid_spearman = (
                float(corr) if corr is not None and not np.isnan(corr) else None
            )

    return {
        "n_samples": int(raw.shape[0]),
        "K_a": int(K_a),
        "K_b": int(K_b),
        "ari": round(ari, 4),
        "nmi": round(nmi, 4),
        "centroid_spearman_raw": (
            round(centroid_spearman, 4) if centroid_spearman is not None else None
        ),
    }


def run(
    checkpoint: Path,
    participants: Path,
    preprocessor: Path,
    output_dir: Path,
    second_checkpoint: Path | None = None,
    noise_stds: tuple[float, ...] = (0.02, 0.05, 0.1, 0.2),
    n_trials: int = 10,
    seed: int = 42,
    device: str = "cpu",
) -> dict[str, Any]:
    """noise robustness 와 (있으면) seed-pair 비교를 JSON 으로 저장."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    nr = noise_robustness(
        checkpoint=checkpoint,
        participants=participants,
        preprocessor=preprocessor,
        noise_stds=noise_stds,
        n_trials=n_trials,
        seed=seed,
        device=device,
    )
    (output_dir / "noise_robustness.json").write_text(json.dumps(nr, indent=2))

    seed_cmp: dict[str, Any] | None = None
    if second_checkpoint is not None:
        seed_cmp = compare_two_seeds(
            checkpoint_a=checkpoint,
            checkpoint_b=second_checkpoint,
            participants=participants,
            preprocessor=preprocessor,
            device=device,
        )
        (output_dir / "seed_stability.json").write_text(
            json.dumps(seed_cmp, indent=2)
        )

    return {"noise_robustness": nr, "seed_stability": seed_cmp}


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Personality VQ stability tests.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--participants", required=True)
    p.add_argument("--preprocessor", required=True)
    p.add_argument("--output_dir", default="reports/personality_vq/stability")
    p.add_argument(
        "--second_checkpoint",
        default=None,
        help="다른 seed 로 학습한 checkpoint. 주어지면 ARI/NMI + centroid Spearman 비교.",
    )
    p.add_argument(
        "--noise_stds",
        type=float,
        nargs="+",
        default=[0.02, 0.05, 0.1, 0.2],
    )
    p.add_argument("--n_trials", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cpu")
    return p.parse_args()


if __name__ == "__main__":
    ns = _parse_args()
    out = run(
        checkpoint=Path(ns.checkpoint),
        participants=Path(ns.participants),
        preprocessor=Path(ns.preprocessor),
        output_dir=Path(ns.output_dir),
        second_checkpoint=(
            Path(ns.second_checkpoint) if ns.second_checkpoint else None
        ),
        noise_stds=tuple(ns.noise_stds),
        n_trials=ns.n_trials,
        seed=ns.seed,
        device=ns.device,
    )
    print(json.dumps(out, indent=2, default=str))
