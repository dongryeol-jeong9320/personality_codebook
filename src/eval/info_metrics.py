"""Information preservation metrics — per-trait RMSE + R² (raw / transformed).

`docs/personality_vq.md` §A-1 의 정보 보존 지표를 계산해 JSON+CSV 로 저장한다.
- 전체 / train / val 세 split 에서 동일한 metric set 을 측정한다.
- per-trait RMSE 와 R² 를 trait (E, A, C, N, O) 별로 분리해, 어떤 trait 이 잘
  보존되고 어떤 trait 이 collapse 되는지 한눈에 확인한다.

사용 예::

    pixi run python -m eval.info_metrics \\
        --checkpoint checkpoints/personality_vq/best.pt \\
        --participants data/participants.csv \\
        --preprocessor artifacts/personality_vq/preprocessor.pkl \\
        --output_dir reports/personality_vq/info
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch

from datasets.personality_dataset import (
    TRAIT_COLUMNS,
    TRAIT_SHORT,
    deterministic_split,
    load_valid_frame,
)
from models.personality_vq import (
    PersonalityContinuousConfig,
    PersonalityEncoder,
    PersonalityVQConfig,
)


@dataclass
class InfoReport:
    """한 split 에서의 정보 보존 metric 묶음.

    Attributes:
        split: ``"all"`` / ``"train"`` / ``"val"``.
        n_samples: 해당 split sample 수.
        recon_mse_transformed: 표준화 공간 MSE.
        recon_mse_raw: raw `[1, 5]` 공간 MSE.
        rmse_raw: ``sqrt(recon_mse_raw)``.
        r2_transformed: 표준화 공간 R².
        r2_raw: raw 공간 R².
        per_trait_rmse_raw: trait 별 raw RMSE.
        per_trait_r2_raw: trait 별 raw R².
    """

    split: str
    n_samples: int
    recon_mse_transformed: float
    recon_mse_raw: float
    rmse_raw: float
    r2_transformed: float
    r2_raw: float
    per_trait_rmse_raw: dict[str, float]
    per_trait_r2_raw: dict[str, float]

    def flat_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "split": self.split,
            "n_samples": int(self.n_samples),
            "recon_mse_transformed": round(self.recon_mse_transformed, 5),
            "recon_mse_raw": round(self.recon_mse_raw, 5),
            "rmse_raw": round(self.rmse_raw, 5),
            "r2_transformed": round(self.r2_transformed, 4),
            "r2_raw": round(self.r2_raw, 4),
        }
        for t in TRAIT_SHORT:
            out[f"rmse_raw_{t}"] = round(self.per_trait_rmse_raw[t], 4)
            out[f"r2_raw_{t}"] = round(self.per_trait_r2_raw[t], 4)
        return out


def load_encoder_from_checkpoint(
    checkpoint_path: Path, device: str = "cpu"
) -> tuple[PersonalityEncoder, dict[str, Any]]:
    """`PersonalityEncoder` checkpoint 를 읽어 모델과 ckpt dict 를 함께 반환한다."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = ckpt.get("config", {})
    vq_cfg = PersonalityVQConfig(**config.get("vq", {}))
    res_cfg = PersonalityContinuousConfig(**config.get("residual", {}))
    encoder = PersonalityEncoder(vq_cfg, res_cfg).to(device)
    encoder.load_state_dict(ckpt.get("model", ckpt), strict=False)
    encoder.eval()
    return encoder, ckpt


def _r2(
    predictions: np.ndarray,
    targets: np.ndarray,
    axis: int | None = None,
) -> float | np.ndarray:
    """``R² = 1 - Σ(y - ŷ)² / Σ(y - ȳ)²``. axis 가 주어지면 축별 R².

    분모가 0 에 가까운 경우 ``-inf`` 가 나오지 않도록 epsilon clip 한다.
    """
    mean = targets.mean(axis=axis, keepdims=True)
    ss_res = ((targets - predictions) ** 2).sum(axis=axis)
    ss_tot = ((targets - mean) ** 2).sum(axis=axis)
    return 1.0 - ss_res / np.maximum(ss_tot, 1e-12)


def compute_info_report(
    checkpoint: Path,
    participants: Path,
    preprocessor: Path,
    split: str = "all",
    val_ratio: float = 0.1,
    seed: int = 42,
    device: str = "cpu",
) -> InfoReport:
    """`split` 에 해당하는 sample 만 골라 recon metric 을 계산한다.

    Args:
        checkpoint: 학습된 PersonalityEncoder ``.pt``.
        participants: raw ``participants.csv``.
        preprocessor: 학습 시 fit 한 sklearn transformer (joblib).
        split: ``"all"`` / ``"train"`` / ``"val"``.
        val_ratio: train/val 분할 비율. checkpoint 가 학습된 split 과 같아야 의미.
        seed: split 의 random seed.
        device: torch device.

    Returns:
        `InfoReport` 인스턴스.
    """
    encoder, _ = load_encoder_from_checkpoint(checkpoint, device=device)
    pp = joblib.load(preprocessor)
    df = load_valid_frame(participants)
    raw_all = df[list(TRAIT_COLUMNS)].to_numpy(dtype=np.float32)

    if split == "all":
        sel = np.arange(len(raw_all))
    elif split in ("train", "val"):
        train_idx, val_idx = deterministic_split(len(raw_all), val_ratio, seed)
        sel = train_idx if split == "train" else val_idx
    else:
        raise ValueError(f"unknown split: {split}")

    raw = raw_all[sel]
    transformed = pp.transform(raw).astype(np.float32)
    with torch.no_grad():
        x_t = torch.from_numpy(transformed).to(device)
        out = encoder(x_t)
        recon_t = out.info["recon"].cpu().numpy().astype(np.float32)
    recon_raw = np.clip(
        pp.inverse_transform(recon_t).astype(np.float32), 1.0, 5.0
    )

    mse_t = float(((transformed - recon_t) ** 2).mean())
    mse_raw = float(((raw - recon_raw) ** 2).mean())
    rmse_raw = float(np.sqrt(mse_raw))
    r2_t = float(_r2(recon_t, transformed))
    r2_raw = float(_r2(recon_raw, raw))

    per_trait_rmse: dict[str, float] = {}
    per_trait_r2: dict[str, float] = {}
    r2_arr = _r2(recon_raw, raw, axis=0)
    for i, name in enumerate(TRAIT_SHORT):
        per_trait_rmse[name] = float(
            np.sqrt(((raw[:, i] - recon_raw[:, i]) ** 2).mean())
        )
        per_trait_r2[name] = float(r2_arr[i])

    return InfoReport(
        split=split,
        n_samples=int(raw.shape[0]),
        recon_mse_transformed=mse_t,
        recon_mse_raw=mse_raw,
        rmse_raw=rmse_raw,
        r2_transformed=r2_t,
        r2_raw=r2_raw,
        per_trait_rmse_raw=per_trait_rmse,
        per_trait_r2_raw=per_trait_r2,
    )


def run(
    checkpoint: Path,
    participants: Path,
    preprocessor: Path,
    output_dir: Path,
    val_ratio: float = 0.1,
    seed: int = 42,
    device: str = "cpu",
) -> dict[str, Any]:
    """전체/train/val 세 split 보고서를 CSV + JSON 으로 저장한다."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        compute_info_report(
            checkpoint, participants, preprocessor,
            split=s, val_ratio=val_ratio, seed=seed, device=device,
        ).flat_dict()
        for s in ("all", "train", "val")
    ]
    pd.DataFrame(rows).to_csv(output_dir / "info_metrics.csv", index=False)
    (output_dir / "info_metrics.json").write_text(json.dumps(rows, indent=2))
    return {"rows": rows}


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Information preservation metrics.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--participants", required=True)
    p.add_argument("--preprocessor", required=True)
    p.add_argument("--output_dir", default="reports/personality_vq/info")
    p.add_argument("--val_ratio", type=float, default=0.1)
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
        val_ratio=ns.val_ratio,
        seed=ns.seed,
        device=ns.device,
    )
    print(json.dumps(out, indent=2))
