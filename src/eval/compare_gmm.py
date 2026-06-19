"""GMM baseline 과 학습된 Personality VQ 의 비교.

§A-5 의 두 번째 baseline (Gaussian Mixture). K-Means 가 hard nearest-centroid 라면
GMM 은 soft assignment 의 정점에 해당한다. ``compare_kmeans`` 와 동일한
``ClusterReport`` 포맷을 재사용해 표·시각화 비교가 가능하다.

산출물:

- ``gmm_vs_vq_table.csv``       : ``ClusterReport.metric_row()`` 컬럼.
- ``gmm_vs_vq_summary.json``    : 동일 내용 JSON.
- ``gmm_usage_k<K>.png``        : K 별 usage 막대그래프.
- ``gmm_vs_vq_centroid_tsne.png``: raw centroid 합쳐서 동일 t-SNE 좌표계에 표시.

사용 예::

    pixi run python -m eval.compare_gmm \\
        --checkpoint checkpoints/personality_vq/best.pt \\
        --participants data/participants.csv \\
        --preprocessor artifacts/personality_vq/preprocessor.pkl \\
        --output_dir reports/personality_vq/gmm
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

from eval.compare_kmeans import (
    ClusterReport,
    _augment,
    _silhouette,
    _usage_stats,
    _within_between,
    plot_centroid_tsne,
    plot_usage_bar,
    vq_report,
)
from eval.visualize_codebook import _load_valid_big5, build_snapshot


def fit_gmm_report(
    X_transformed: np.ndarray,
    X_raw: np.ndarray,
    raw_inverse_fn,
    K: int,
    n_copies: int = 5,
    noise_std: float = 0.02,
    seed: int = 42,
    n_init: int = 3,
) -> ClusterReport:
    """§3.2 정적 증강 + GMM 을 fit 한 뒤 비교 metric 을 계산한다.

    Args:
        X_transformed: 표준화 공간 sample. shape ``[N, D]``.
        X_raw: raw `[1, 5]` sample. shape ``[N, 5]``.
        raw_inverse_fn: 표준화 centroid 를 raw 로 되돌리는 callable.
        K: GMM component 수.
        n_copies: 정적 증강 복제 횟수.
        noise_std: 정적 증강 노이즈 std.
        seed: random seed.
        n_init: GMM n_init.

    Returns:
        `ClusterReport` (``kind="gmm"``).
    """
    X_aug = _augment(
        X_transformed, n_copies=n_copies, noise_std=noise_std, seed=seed
    )
    gmm = GaussianMixture(
        n_components=K,
        covariance_type="full",
        n_init=n_init,
        max_iter=200,
        random_state=seed,
    ).fit(X_aug)

    labels = gmm.predict(X_transformed)
    centroids_t = gmm.means_.astype(np.float32)
    raw_centroids = np.clip(raw_inverse_fn(centroids_t), 1.0, 5.0)

    counts, min_r, max_r, perplex, active = _usage_stats(labels, K)
    sil = _silhouette(X_transformed, labels, seed=seed)
    recon_t = centroids_t[labels]
    raw_recon = raw_centroids[labels]
    mse_t = float(((X_transformed - recon_t) ** 2).mean())
    mse_raw = float(((X_raw - raw_recon) ** 2).mean())
    within, between = _within_between(X_transformed, labels, K)

    return ClusterReport(
        name=f"gmm_k{K}",
        kind="gmm",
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


def compare(
    checkpoint: Path,
    participants: Path,
    preprocessor: Path,
    output_dir: Path,
    gmm_ks: tuple[int, ...] = (32, 64),
    n_copies: int = 5,
    noise_std: float = 0.02,
    seed: int = 42,
    device: str = "cpu",
) -> dict[str, Any]:
    """GMM baseline 들을 fit 하고 VQ 와 비교 산출물을 만든다."""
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

    gmm_reports: list[ClusterReport] = []
    for K in gmm_ks:
        rep = fit_gmm_report(
            X_transformed=X_transformed,
            X_raw=X_raw,
            raw_inverse_fn=pp.inverse_transform,
            K=K,
            n_copies=n_copies,
            noise_std=noise_std,
            seed=seed,
        )
        gmm_reports.append(rep)
        plot_usage_bar(rep, output_dir / f"gmm_usage_k{K}.png")

    closest = min(gmm_reports, key=lambda r: abs(r.K - vq_rep.K))
    plot_centroid_tsne(
        km_report=closest,
        vq_report_=vq_rep,
        out_path=output_dir / "gmm_vs_vq_centroid_tsne.png",
        seed=seed,
    )

    all_reports = gmm_reports + [vq_rep]
    table = pd.DataFrame([r.metric_row() for r in all_reports])
    table.to_csv(output_dir / "gmm_vs_vq_table.csv", index=False)

    summary = {
        "vq_K": vq_rep.K,
        "gmm_Ks": list(gmm_ks),
        "rows": table.to_dict(orient="records"),
        "paired_gmm_for_tsne": closest.name,
        "outputs": sorted(p.name for p in output_dir.iterdir()),
    }
    (output_dir / "gmm_vs_vq_summary.json").write_text(
        json.dumps(summary, indent=2)
    )
    return summary


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="GMM baseline vs Personality VQ comparison."
    )
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--participants", required=True)
    p.add_argument("--preprocessor", required=True)
    p.add_argument("--output_dir", default="reports/personality_vq/gmm")
    p.add_argument(
        "--gmm_ks", type=int, nargs="+", default=[32, 64]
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
        gmm_ks=tuple(ns.gmm_ks),
        n_copies=ns.n_copies,
        noise_std=ns.noise_std,
        seed=ns.seed,
        device=ns.device,
    )
