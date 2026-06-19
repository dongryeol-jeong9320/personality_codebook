"""K-Means baseline 과 학습된 Personality VQ 의 정량/정성 비교.

`docs/personality_vq.md` §7 Phase B 의 K-Means baseline 을 fit 한 뒤 §6/§9 metric
으로 VQ 와 나란히 비교한다. K-Means 입력은 §3.1 의 표준화된 Big Five 이고, §3.2 의
정적 Gaussian-noise 증강(5~10 복제)을 적용한다.

산출물:

- ``kmeans_vs_vq_table.csv``    : 모델별 active code 수, usage, perplexity,
  silhouette, recon MSE 를 한 표에 정리.
- ``kmeans_vs_vq_summary.json`` : 동일 내용을 JSON 으로 저장.
- ``kmeans_vs_vq_tsne.png``     : K-Means centroid (VQ 와 동일한 K) 와 VQ raw
  centroid 를 같은 t-SNE 좌표계에 함께 표시. raw `[1, 5]` 5D 공간에서 투영해
  두 방법의 centroid 가 직접 비교 가능하다.
- ``kmeans_usage_k<K>.png``     : K-Means K 별 usage 막대그래프.

사용 예::

    pixi run python -m eval.compare_kmeans \\
        --checkpoint checkpoints/personality_vq/best.pt \\
        --participants data/participants.csv \\
        --preprocessor artifacts/personality_vq/preprocessor.pkl \\
        --output_dir reports/personality_vq/kmeans
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import entropy
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from eval.visualize_codebook import (  # noqa: E402
    TRAIT_COLUMNS,
    TRAIT_SHORT,
    _load_valid_big5,
    _short_label,
    build_snapshot,
)


@dataclass
class ClusterReport:
    """K-Means 또는 VQ 한 모델의 비교용 metric 묶음.

    Attributes:
        name: 표/그림에 쓰는 표시명. 예: ``"kmeans_k32"``, ``"vq_k32"``.
        kind: ``"kmeans"`` 또는 ``"vq"``.
        K: codebook / cluster 수.
        active_codes: usage > 0 인 code 수.
        active_ratio: ``active_codes / K``.
        min_usage_ratio: 최소 usage 비율.
        max_usage_ratio: 최대 usage 비율.
        perplexity: ``exp(entropy(p_usage))``.
        silhouette: 표준화 공간에서의 silhouette score.
        recon_mse_transformed: 표준화 공간 sample-to-assigned-centroid MSE.
        recon_mse_raw: raw `[1, 5]` 공간 sample-to-assigned-centroid MSE.
        raw_centroids: raw `[1, 5]` centroid. shape ``[K, 5]``.
        labels: 각 sample 의 할당 code id. shape ``[N]``.
        usage: 각 code 의 sample count. shape ``[K]``.
    """

    name: str
    kind: str
    K: int
    active_codes: int
    active_ratio: float
    min_usage_ratio: float
    max_usage_ratio: float
    perplexity: float
    silhouette: float
    recon_mse_transformed: float
    recon_mse_raw: float
    within_cluster_var: float
    between_centroid_dist: float
    raw_centroids: np.ndarray = field(repr=False)
    labels: np.ndarray = field(repr=False)
    usage: np.ndarray = field(repr=False)

    def metric_row(self) -> dict[str, float | int | str]:
        """Comparison table 한 행을 dict 로 반환한다."""
        return {
            "model": self.name,
            "kind": self.kind,
            "K": self.K,
            "active_codes": self.active_codes,
            "active_ratio": round(self.active_ratio, 4),
            "min_usage_ratio": round(self.min_usage_ratio, 4),
            "max_usage_ratio": round(self.max_usage_ratio, 4),
            "perplexity": round(self.perplexity, 3),
            "silhouette": round(self.silhouette, 4),
            "recon_mse_transformed": round(self.recon_mse_transformed, 5),
            "recon_mse_raw": round(self.recon_mse_raw, 5),
            "within_cluster_var": round(self.within_cluster_var, 5),
            "between_centroid_dist": round(self.between_centroid_dist, 5),
        }


def _augment(
    X: np.ndarray,
    n_copies: int,
    noise_std: float,
    seed: int,
) -> np.ndarray:
    """§3.2 정적 Gaussian-noise 증강.

    Args:
        X: 표준화된 Big Five. shape ``[N, D]``.
        n_copies: 복제 횟수.
        noise_std: 노이즈 std.
        seed: random seed.

    Returns:
        ``[N * n_copies, D]`` 증강 결과.
    """
    rng = np.random.default_rng(seed)
    aug = np.concatenate(
        [X + rng.normal(0.0, noise_std, X.shape) for _ in range(n_copies)],
        axis=0,
    )
    # KMeans 의 cython 커널은 dtype 일치가 필요하다(예측 시 float32 입력과 같은 dtype).
    return aug.astype(X.dtype, copy=False)


def _usage_stats(
    labels: np.ndarray, K: int
) -> tuple[np.ndarray, float, float, float, int]:
    """label 배열에서 usage, min/max ratio, perplexity, active code 수를 계산한다."""
    counts = np.bincount(labels, minlength=K).astype(np.float64)
    total = counts.sum()
    p = counts / max(total, 1.0)
    H = float(entropy(p + 1e-12))
    perplex = float(np.exp(H))
    return counts, float(p.min()), float(p.max()), perplex, int((counts > 0).sum())


def _within_between(
    X: np.ndarray, labels: np.ndarray, K: int
) -> tuple[float, float]:
    """Within-cluster variance 와 between-centroid pairwise distance 를 계산한다.

    - within: 각 cluster 내 sample 들의 평균 squared distance(=trace of within-cov).
      ``Σ_k Σ_{i∈k} ||x_i - μ_k||² / N``.
    - between: 비어있지 않은 cluster centroid 들의 pairwise Euclidean 거리 평균.

    Args:
        X: 표준화 공간 sample 행렬. shape ``[N, D]``.
        labels: cluster id. shape ``[N]``.
        K: cluster 수.

    Returns:
        ``(within, between)`` 두 스칼라.
    """
    from scipy.spatial.distance import pdist

    centroids: list[np.ndarray] = []
    within_sum = 0.0
    n_total = 0
    for k in range(K):
        mask = labels == k
        n_k = int(mask.sum())
        if n_k == 0:
            continue
        c = X[mask].mean(axis=0)
        centroids.append(c)
        within_sum += float(((X[mask] - c) ** 2).sum())
        n_total += n_k
    within = within_sum / max(n_total, 1)
    if len(centroids) > 1:
        between = float(pdist(np.stack(centroids)).mean())
    else:
        between = 0.0
    return within, between


def _silhouette(X: np.ndarray, labels: np.ndarray, seed: int) -> float:
    """K-Means/VQ 공통 silhouette. 단일 클러스터면 NaN 대신 0 을 반환한다."""
    if len(np.unique(labels)) < 2:
        return 0.0
    n = X.shape[0]
    return float(
        silhouette_score(
            X, labels, sample_size=min(2000, n), random_state=seed
        )
    )


def fit_kmeans_report(
    X_transformed: np.ndarray,
    X_raw: np.ndarray,
    raw_inverse_fn,
    K: int,
    n_copies: int = 5,
    noise_std: float = 0.02,
    seed: int = 42,
    n_init: int = 20,
) -> ClusterReport:
    """§3.2 정적 증강 + K-Means 를 fit 하고 비교 metric 을 계산한다.

    Args:
        X_transformed: 표준화된 Big Five. shape ``[N, D]``.
        X_raw: raw `[1, 5]` Big Five. shape ``[N, 5]``.
        raw_inverse_fn: 표준화된 centroid 를 raw 로 되돌리는 callable.
        K: 클러스터 수.
        n_copies: 정적 증강 복제 횟수 (§3.2 권장 5~10).
        noise_std: 노이즈 std (§3.2 권장 0.02~0.05).
        seed: random seed.
        n_init: KMeans n_init.

    Returns:
        `ClusterReport` 인스턴스.
    """
    X_aug = _augment(X_transformed, n_copies=n_copies, noise_std=noise_std, seed=seed)
    km = KMeans(n_clusters=K, n_init=n_init, random_state=seed).fit(X_aug)

    labels = km.predict(X_transformed)
    centroids_t = km.cluster_centers_
    raw_centroids = np.clip(raw_inverse_fn(centroids_t), 1.0, 5.0)

    counts, min_r, max_r, perplex, active = _usage_stats(labels, K)
    sil = _silhouette(X_transformed, labels, seed=seed)
    recon_t = centroids_t[labels]
    raw_recon = raw_centroids[labels]
    mse_t = float(((X_transformed - recon_t) ** 2).mean())
    mse_raw = float(((X_raw - raw_recon) ** 2).mean())
    within, between = _within_between(X_transformed, labels, K)

    return ClusterReport(
        name=f"kmeans_k{K}",
        kind="kmeans",
        K=K,
        active_codes=active,
        active_ratio=active / K,
        min_usage_ratio=min_r,
        max_usage_ratio=max_r,
        perplexity=perplex,
        silhouette=sil,
        recon_mse_transformed=mse_t,
        recon_mse_raw=mse_raw,
        within_cluster_var=within,
        between_centroid_dist=between,
        raw_centroids=raw_centroids,
        labels=labels,
        usage=counts,
    )


def vq_report(
    snapshot,
    X_transformed: np.ndarray,
    X_raw: np.ndarray,
    seed: int = 42,
) -> ClusterReport:
    """`build_snapshot` 결과에서 K-Means 와 같은 metric 을 계산한다.

    Args:
        snapshot: ``visualize_codebook.build_snapshot`` 의 반환값.
        X_transformed: 표준화된 Big Five. shape ``[N, D]``.
        X_raw: raw `[1, 5]` Big Five. shape ``[N, 5]``.
        seed: random seed (silhouette sampling 용).
    """
    if snapshot.sample_indices is None:
        raise ValueError(
            "vq_report needs snapshot.sample_indices "
            "(participants + preprocessor 인자가 필요하다)"
        )
    K = snapshot.num_codes
    labels = snapshot.sample_indices.astype(np.int64)
    raw_centroids = snapshot.raw_centroids

    counts, min_r, max_r, perplex, active = _usage_stats(labels, K)
    sil = _silhouette(X_transformed, labels, seed=seed)

    # VQ 의 transformed-space recon: encoder→decoder 결과 대신, sample latent 와
    # 그 sample 이 양자화된 code 사이의 거리를 추적해도 같은 정보를 준다. 다만
    # K-Means 와 fair 비교를 위해 표준화된 입력 자체와 표준화된 raw_centroid 의
    # 표준화 transform 비교가 필요한데, snapshot 에는 transformed centroid 가
    # 직접 없다. 대신 raw 공간에서의 MSE 로 통일해 비교한다.
    raw_recon = raw_centroids[labels]
    mse_raw = float(((X_raw - raw_recon) ** 2).mean())
    # transformed MSE 는 encoder latent 와 그 latent 가 양자화된 code 의 latent
    # 사이 거리 (= commitment 직전 정보) 로 산출한다.
    z_e = snapshot.sample_latents
    if z_e is not None:
        z_q = snapshot.codebook[labels]
        mse_t = float(((z_e - z_q) ** 2).mean())
    else:
        mse_t = float("nan")
    within, between = _within_between(X_transformed, labels, K)

    return ClusterReport(
        name=f"vq_k{K}",
        kind="vq",
        K=K,
        active_codes=active,
        active_ratio=active / K,
        min_usage_ratio=min_r,
        max_usage_ratio=max_r,
        perplexity=perplex,
        silhouette=sil,
        recon_mse_transformed=mse_t,
        recon_mse_raw=mse_raw,
        within_cluster_var=within,
        between_centroid_dist=between,
        raw_centroids=raw_centroids,
        labels=labels,
        usage=counts,
    )


def plot_usage_bar(report: ClusterReport, out_path: Path) -> None:
    """K-Means/VQ 한 모델의 code usage 막대그래프."""
    fig, ax = plt.subplots(figsize=(max(8, report.K * 0.18), 4))
    ratios = report.usage / max(report.usage.sum(), 1.0)
    ax.bar(np.arange(report.K), ratios, color="#1f77b4", edgecolor="black", linewidth=0.3)
    ax.axhline(1.0 / report.K, color="gray", linestyle="--", linewidth=0.8, label="uniform")
    ax.axhline(0.01, color="red", linestyle=":", linewidth=0.8, label="§6 min target 1%")
    ax.set_xlabel("code id")
    ax.set_ylabel("usage ratio")
    ax.set_title(
        f"{report.name}: active {report.active_codes}/{report.K} "
        f"(ratio {report.active_ratio:.2f}), "
        f"perplex {report.perplexity:.1f}"
    )
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_centroid_tsne(
    km_report: ClusterReport,
    vq_report_: ClusterReport,
    out_path: Path,
    perplexity: float = 5.0,
    seed: int = 42,
) -> None:
    """K-Means centroid 와 VQ raw centroid 를 같은 t-SNE 좌표계에 함께 표시한다.

    raw `[1, 5]` 공간에서 t-SNE 를 돌리므로 latent 차원이 다른 두 방법을 직접
    비교할 수 있다.

    Args:
        km_report: K-Means report (VQ 와 같은 K 권장).
        vq_report_: VQ report.
        out_path: 저장 경로.
        perplexity: t-SNE perplexity.
        seed: random seed.
    """
    km_pts = km_report.raw_centroids
    vq_pts = vq_report_.raw_centroids
    combined = np.concatenate([km_pts, vq_pts], axis=0)
    n = combined.shape[0]
    perp = min(perplexity, max(2.0, (n - 1) / 3.0))
    emb = TSNE(
        n_components=2,
        perplexity=perp,
        random_state=seed,
        init="pca",
        learning_rate="auto",
    ).fit_transform(combined)

    km_emb = emb[: km_pts.shape[0]]
    vq_emb = emb[km_pts.shape[0] :]

    fig, ax = plt.subplots(figsize=(10, 8))
    km_usage = km_report.usage / max(km_report.usage.sum(), 1.0)
    vq_usage = vq_report_.usage / max(vq_report_.usage.sum(), 1.0)
    km_size = 60 + 600 * (km_usage / (km_usage.max() + 1e-8))
    vq_size = 60 + 600 * (vq_usage / (vq_usage.max() + 1e-8))

    ax.scatter(
        km_emb[:, 0], km_emb[:, 1],
        s=km_size, c=km_pts[:, 4], cmap="viridis",
        marker="o", edgecolors="black", linewidths=0.8, alpha=0.85,
        vmin=1.0, vmax=5.0, label=f"K-Means K={km_report.K}",
    )
    sc = ax.scatter(
        vq_emb[:, 0], vq_emb[:, 1],
        s=vq_size, c=vq_pts[:, 4], cmap="viridis",
        marker="X", edgecolors="red", linewidths=1.2, alpha=0.9,
        vmin=1.0, vmax=5.0, label=f"VQ K={vq_report_.K}",
    )

    for i, (x, y) in enumerate(km_emb):
        ax.annotate(
            f"km{i}: {_short_label(km_pts[i])}",
            (x, y), fontsize=6, xytext=(4, 4), textcoords="offset points",
            color="black",
        )
    for i, (x, y) in enumerate(vq_emb):
        ax.annotate(
            f"vq{i}: {_short_label(vq_pts[i])}",
            (x, y), fontsize=6, xytext=(4, -8), textcoords="offset points",
            color="darkred",
        )

    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("Openness centroid (raw [1, 5])")
    ax.set_title(
        "Centroid t-SNE on raw [1, 5] space — K-Means (circle) vs VQ (X)"
    )
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _label_centroid_2d(
    sample_emb: np.ndarray, labels: np.ndarray, K: int
) -> np.ndarray:
    """각 cluster 의 sample 들의 2D 평균 좌표를 centroid 표시 위치로 쓴다.

    sklearn TSNE 에는 ``transform`` 이 없어 학습된 좌표계로 새 점을 투영할 수
    없다. 따라서 cluster 의 centroid 는 자기 sample 들의 2D 위치 평균으로 표시한다.

    Args:
        sample_emb: t-SNE 결과. shape ``[N, 2]``.
        labels: 각 sample 의 cluster/code id. shape ``[N]``.
        K: cluster 수.

    Returns:
        ``[K, 2]`` 좌표. 빈 cluster 는 NaN.
    """
    out = np.full((K, 2), np.nan, dtype=np.float32)
    for k in range(K):
        mask = labels == k
        if mask.any():
            out[k] = sample_emb[mask].mean(axis=0)
    return out


def plot_sidebyside_methods(
    km_report: ClusterReport,
    vq_report_: ClusterReport,
    codebook_latent: np.ndarray,
    sample_latents: np.ndarray,
    X_transformed: np.ndarray,
    out_path: Path,
    sample_perplexity: float = 30.0,
    seed: int = 42,
    cmap_name: str = "tab20",
) -> None:
    """좌: K-Means 개성 분류 결과 · 우: VQ 분류 결과를 같은 형식으로 나란히 그린다.

    두 패널 모두 sample 산점도 + cluster centroid 빨간 X 형식이다. 좌측은
    표준화된 Big Five 5D 공간을 t-SNE 로 투영해 K-Means 결과를 보이고, 우측은
    VQ encoder latent (``code_dim`` 공간)에 sample latent 와 codebook 을 함께
    t-SNE 투영해 VQ 결과를 보인다.

    Args:
        km_report: K-Means 결과 (VQ 와 같은 K 권장).
        vq_report_: VQ 결과.
        codebook_latent: VQ codebook entry. shape ``[K, code_dim]``.
        sample_latents: VQ encoder 출력. shape ``[N, code_dim]``.
        X_transformed: 표준화된 Big Five sample 행렬. shape ``[N, 5]``.
        out_path: 출력 PNG 경로.
        sample_perplexity: 양쪽 sample t-SNE perplexity.
        seed: random seed.
        cmap_name: cluster id 매핑 cmap. 기본 ``nipy_spectral``.
    """
    fig, axes = plt.subplots(1, 2, figsize=(17, 8))

    # ----- 좌: K-Means classification on samples -----
    n = X_transformed.shape[0]
    perp_l = min(sample_perplexity, max(2.0, (n - 1) / 3.0))
    left_emb = TSNE(
        n_components=2,
        perplexity=perp_l,
        random_state=seed,
        init="pca",
        learning_rate="auto",
    ).fit_transform(X_transformed)

    axes[0].scatter(
        left_emb[:, 0],
        left_emb[:, 1],
        s=20,
        c=km_report.labels,
        cmap=cmap_name,
        linewidths=0,
        vmin=0,
        vmax=max(km_report.K - 1, 1),
    )
    km_centroids_2d = _label_centroid_2d(left_emb, km_report.labels, km_report.K)
    valid = ~np.isnan(km_centroids_2d[:, 0])
    axes[0].scatter(
        km_centroids_2d[valid, 0],
        km_centroids_2d[valid, 1],
        s=45,
        c="red",
        marker="X",
        linewidths=0.4,
        zorder=3,
    )
    axes[0].set_title(
        f"Left: K-Means K={km_report.K} on standardized Big Five\n"
        f"active {km_report.active_codes}/{km_report.K}, "
        f"perplex {km_report.perplexity:.1f}, "
        f"silhouette {km_report.silhouette:.3f}, "
        f"recon_raw {km_report.recon_mse_raw:.3f}"
    )
    axes[0].set_xlabel("t-SNE 1")
    axes[0].set_ylabel("t-SNE 2")

    # ----- 우: VQ classification on encoder latents -----
    K = codebook_latent.shape[0]
    joint = np.concatenate([sample_latents, codebook_latent], axis=0)
    n_joint = joint.shape[0]
    perp_r = min(sample_perplexity, max(2.0, (n_joint - 1) / 3.0))
    right_full = TSNE(
        n_components=2,
        perplexity=perp_r,
        random_state=seed,
        init="pca",
        learning_rate="auto",
    ).fit_transform(joint)
    n_samples = sample_latents.shape[0]
    right_emb = right_full[:n_samples]
    code_emb = right_full[n_samples:]

    axes[1].scatter(
        right_emb[:, 0],
        right_emb[:, 1],
        s=20,
        c=vq_report_.labels,
        cmap=cmap_name,
        linewidths=0,
        vmin=0,
        vmax=max(K - 1, 1),
    )
    axes[1].scatter(
        code_emb[:, 0],
        code_emb[:, 1],
        s=45,
        c="red",
        marker="X",
        linewidths=0.4,
        zorder=3,
    )
    axes[1].set_title(
        f"Right: VQ K={K} on encoder latents\n"
        f"active {vq_report_.active_codes}/{K}, "
        f"perplex {vq_report_.perplexity:.1f}, "
        f"silhouette {vq_report_.silhouette:.3f}, "
        f"recon_raw {vq_report_.recon_mse_raw:.3f}"
    )
    axes[1].set_xlabel("t-SNE 1")
    axes[1].set_ylabel("t-SNE 2")

    fig.suptitle(
        "K-Means personality classification (left) vs VQ classification (right)",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def compare(
    checkpoint: Path,
    participants: Path,
    preprocessor: Path,
    output_dir: Path,
    kmeans_ks: tuple[int, ...] = (32, 64, 128),
    n_copies: int = 5,
    noise_std: float = 0.02,
    seed: int = 42,
    device: str = "cpu",
) -> dict[str, object]:
    """K-Means baseline 들을 fit 하고 VQ 와 비교 산출물을 만든다.

    Args:
        checkpoint: PersonalityEncoder checkpoint.
        participants: raw participants.csv.
        preprocessor: 학습 때 쓴 joblib 변환 객체.
        output_dir: 산출물 저장 경로.
        kmeans_ks: K-Means K 후보들 (§7 Phase B 권장 {32, 64, 128}).
        n_copies: 정적 증강 복제 횟수.
        noise_std: 정적 증강 노이즈 std.
        seed: random seed.
        device: torch device.

    Returns:
        비교 표 + active VQ K 정보를 담은 dict.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pp = joblib.load(preprocessor)
    X_raw = _load_valid_big5(Path(participants))
    X_transformed = pp.transform(X_raw).astype(np.float32)

    snapshot = build_snapshot(
        checkpoint_path=Path(checkpoint),
        participants_csv=Path(participants),
        preprocessor_path=Path(preprocessor),
        device=device,
    )
    vq_rep = vq_report(snapshot, X_transformed, X_raw, seed=seed)

    km_reports: list[ClusterReport] = []
    for K in kmeans_ks:
        rep = fit_kmeans_report(
            X_transformed=X_transformed,
            X_raw=X_raw,
            raw_inverse_fn=pp.inverse_transform,
            K=K,
            n_copies=n_copies,
            noise_std=noise_std,
            seed=seed,
        )
        km_reports.append(rep)
        plot_usage_bar(rep, output_dir / f"kmeans_usage_k{K}.png")

    plot_usage_bar(vq_rep, output_dir / f"vq_usage_k{vq_rep.K}.png")

    # 가장 가까운 K 의 K-Means 와 VQ 를 같은 t-SNE 좌표계에 비교 (raw 공간).
    closest = min(km_reports, key=lambda r: abs(r.K - vq_rep.K))
    plot_centroid_tsne(
        km_report=closest,
        vq_report_=vq_rep,
        out_path=output_dir / "kmeans_vs_vq_tsne.png",
        seed=seed,
    )

    # 좌: K-Means 개성 분류 결과 · 우: VQ encoder latent 위의 분류 결과 — 한 그림에 나란히.
    plot_sidebyside_methods(
        km_report=closest,
        vq_report_=vq_rep,
        codebook_latent=snapshot.codebook,
        sample_latents=snapshot.sample_latents,
        X_transformed=X_transformed,
        out_path=output_dir / "kmeans_vs_vq_sidebyside.png",
        seed=seed,
    )

    all_reports = km_reports + [vq_rep]
    table = pd.DataFrame([r.metric_row() for r in all_reports])
    table.to_csv(output_dir / "kmeans_vs_vq_table.csv", index=False)

    summary = {
        "vq_K": vq_rep.K,
        "kmeans_Ks": list(kmeans_ks),
        "rows": table.to_dict(orient="records"),
        "paired_kmeans_for_tsne": closest.name,
        "outputs": sorted(p.name for p in output_dir.iterdir()),
    }
    (output_dir / "kmeans_vs_vq_summary.json").write_text(
        json.dumps(summary, indent=2)
    )
    return summary


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="K-Means baseline vs Personality VQ comparison."
    )
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--participants", required=True)
    p.add_argument("--preprocessor", required=True)
    p.add_argument("--output_dir", default="reports/personality_vq/kmeans")
    p.add_argument(
        "--kmeans_ks",
        type=int,
        nargs="+",
        default=[32, 64, 128],
        help="K-Means K 후보 (§7 Phase B 권장 {32, 64, 128}).",
    )
    p.add_argument("--n_copies", type=int, default=5)
    p.add_argument("--noise_std", type=float, default=0.02)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cpu")
    return p.parse_args()


if __name__ == "__main__":
    ns = _parse_args()
    compare(
        checkpoint=Path(ns.checkpoint),
        participants=Path(ns.participants),
        preprocessor=Path(ns.preprocessor),
        output_dir=Path(ns.output_dir),
        kmeans_ks=tuple(ns.kmeans_ks),
        n_copies=ns.n_copies,
        noise_std=ns.noise_std,
        seed=ns.seed,
        device=ns.device,
    )
