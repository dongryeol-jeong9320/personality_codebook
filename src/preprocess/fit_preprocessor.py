"""Big Five preprocessor 를 fit·save 하는 스크립트.

`docs/personality_vq.md` §3.1 의 변환 정책을 따른다. 기본은 ``StandardScaler``
(trait 별 z-score) 이고, 필요 시 ``PowerTransformer(Yeo-Johnson)`` 또는
``QuantileTransformer(normal)`` 로 fallback 한다. 셋 다 ``fit_transform`` /
``transform`` / ``inverse_transform`` 인터페이스를 공통으로 가지므로 학습/평가
하위 코드는 변환 종류와 무관하게 같은 코드 경로를 쓴다.

사용 예::

    pixi run python -m preprocess.fit_preprocessor \\
        --participants data/participants.csv \\
        --output artifacts/personality_vq/preprocessor.pkl \\
        --transform standard
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import (
    PowerTransformer,
    QuantileTransformer,
    StandardScaler,
)

from datasets.personality_dataset import TRAIT_COLUMNS, load_valid_frame

TRANSFORMS = ("standard", "power", "quantile")


def _build_transform(name: str, n_samples: int, seed: int):
    """이름에 맞는 sklearn transformer 를 만든다."""
    if name == "standard":
        return StandardScaler()
    if name == "power":
        return PowerTransformer(method="yeo-johnson", standardize=True)
    if name == "quantile":
        # §3.1: n_quantiles 는 min(1000, n_valid) 로 제한해 꼬리 잡음을 줄인다.
        n_quantiles = min(1000, n_samples)
        return QuantileTransformer(
            output_distribution="normal",
            n_quantiles=n_quantiles,
            random_state=seed,
        )
    raise ValueError(f"unknown transform: {name}")


def fit_and_save(
    participants_csv: Path,
    output_path: Path,
    transform: str = "standard",
    seed: int = 42,
    stats_path: Path | None = None,
) -> dict[str, object]:
    """valid Big Five 에 transformer 를 fit 한 뒤 joblib 으로 저장한다.

    Args:
        participants_csv: ``participants.csv`` 경로.
        output_path: ``.pkl`` 출력 경로.
        transform: ``standard`` / ``power`` / ``quantile`` 중 하나.
        seed: random seed (quantile 에서만 의미 있음).
        stats_path: 통계 JSON 출력 경로. ``None`` 이면 출력 디렉터리에
            ``preprocess_stats.json`` 으로 저장한다.

    Returns:
        저장된 통계 dict.
    """
    if transform not in TRANSFORMS:
        raise ValueError(f"transform must be one of {TRANSFORMS}, got {transform}")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = load_valid_frame(participants_csv)
    raw = df[list(TRAIT_COLUMNS)].to_numpy(dtype=np.float64)
    n = raw.shape[0]

    pp = _build_transform(transform, n_samples=n, seed=seed)
    transformed = pp.fit_transform(raw)

    joblib.dump(pp, output_path)

    stats = {
        "transform": transform,
        "n_valid": int(n),
        "trait_order": ["E", "A", "C", "N", "O"],
        "raw_mean": raw.mean(axis=0).round(4).tolist(),
        "raw_std": raw.std(axis=0, ddof=0).round(4).tolist(),
        "transformed_mean": transformed.mean(axis=0).round(4).tolist(),
        "transformed_std": transformed.std(axis=0, ddof=0).round(4).tolist(),
        "transformed_min": transformed.min(axis=0).round(4).tolist(),
        "transformed_max": transformed.max(axis=0).round(4).tolist(),
        "preprocessor_path": str(output_path),
        "seed": int(seed),
    }
    if stats_path is None:
        stats_path = output_path.parent / "preprocess_stats.json"
    Path(stats_path).write_text(json.dumps(stats, indent=2))

    return stats


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fit Big Five preprocessor.")
    p.add_argument("--participants", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--transform", choices=TRANSFORMS, default="standard")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--stats", default=None)
    return p.parse_args()


if __name__ == "__main__":
    ns = _parse_args()
    stats = fit_and_save(
        participants_csv=Path(ns.participants),
        output_path=Path(ns.output),
        transform=ns.transform,
        seed=ns.seed,
        stats_path=Path(ns.stats) if ns.stats else None,
    )
    print(json.dumps(stats, indent=2))
