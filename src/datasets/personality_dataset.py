"""Personality dataset — `participants.csv` → 표준화된 Big Five 텐서.

`docs/personality_vq.md` §2 데이터 계약과 §3 전처리를 따른다. ``Undisclosed`` 행은
학습/평가 모두에서 제외한다. 학습 시에는 §3.2 의 dynamic Gaussian noise 증강을
``__getitem__`` 에서 매 호출마다 새로 샘플링한다.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

TRAIT_COLUMNS: tuple[str, ...] = (
    "extraversion_raw",
    "agreeableness_raw",
    "conscientiousness_raw",
    "neuroticism_raw",
    "openness_raw",
)
TRAIT_SHORT: tuple[str, ...] = ("E", "A", "C", "N", "O")


def load_valid_frame(csv_path: str | Path) -> pd.DataFrame:
    """Undisclosed 를 제거한 valid Big Five DataFrame 을 돌려준다.

    Args:
        csv_path: ``participants.csv`` 경로.

    Returns:
        ``vendor_id``, ``participant_id``, 5 trait 컬럼을 가진 DataFrame.
        trait 컬럼은 float dtype.
    """
    df = pd.read_csv(csv_path)
    df = df[df["extraversion_raw"] != "Undisclosed"].reset_index(drop=True)
    for c in TRAIT_COLUMNS:
        df[c] = df[c].astype(float)
    return df


def deterministic_split(
    n: int, val_ratio: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """`[0, n)` 인덱스를 train/val 로 나눈다.

    Args:
        n: 전체 valid sample 수.
        val_ratio: validation 비율. ``[0, 1)``.
        seed: random seed.

    Returns:
        ``(train_idx, val_idx)`` numpy 배열.
    """
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_val = int(round(n * val_ratio))
    return perm[n_val:].copy(), perm[:n_val].copy()


class PersonalityDataset(Dataset):
    """valid Big Five rows + (선택) dynamic Gaussian-noise augmentation.

    Attributes:
        x: 표준화된 Big Five. shape ``[N, 5]``, float32 tensor.
        raw: raw Big Five. shape ``[N, 5]``, float32 tensor.
        meta: ``vendor_id``/``participant_id`` 리스트, 길이 N.
        noise_std: dynamic noise std. 0 이면 끔.
    """

    def __init__(
        self,
        csv_path: str | Path,
        preprocessor_path: str | Path,
        noise_std: float = 0.0,
        indices: np.ndarray | None = None,
    ) -> None:
        df = load_valid_frame(csv_path)
        if indices is not None:
            df = df.iloc[indices].reset_index(drop=True)

        raw = df[list(TRAIT_COLUMNS)].to_numpy(dtype=np.float32)
        pp = joblib.load(preprocessor_path)
        transformed = pp.transform(raw).astype(np.float32)

        self.x = torch.from_numpy(transformed)
        self.raw = torch.from_numpy(raw)
        self.meta = df[["vendor_id", "participant_id"]].to_dict("records")
        self.noise_std = float(noise_std)

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        x = self.x[idx]
        if self.noise_std > 0.0:
            x = x + torch.randn_like(x) * self.noise_std
        return {
            "x": x,
            "raw": self.raw[idx],
            "index": torch.tensor(idx, dtype=torch.long),
        }


__all__ = [
    "TRAIT_COLUMNS",
    "TRAIT_SHORT",
    "PersonalityDataset",
    "load_valid_frame",
    "deterministic_split",
]
