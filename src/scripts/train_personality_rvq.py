"""Personality RVQ-VAE pretraining.

`scripts/train_personality_vq.py` 의 RVQ 버전. ``info["usage"]`` 가 단일 텐서가
아니라 ``info["usage_per_level"]`` (list) 인 점만 다르고 학습 loop / dead-reset /
wandb 로깅 / checkpoint 계약 구조는 동일하다.

사용 예::

    pixi run python -m scripts.train_personality_rvq \\
        --config configs/personality_rvq.yaml
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from scipy.stats import entropy
from torch.utils.data import DataLoader

try:
    import wandb

    _HAS_WANDB = True
except ImportError:  # pragma: no cover
    wandb = None  # type: ignore[assignment]
    _HAS_WANDB = False

from datasets.personality_dataset import (
    PersonalityDataset,
    TRAIT_SHORT,
    deterministic_split,
    load_valid_frame,
)
from models.personality_rvq import (
    PersonalityRVQConfig,
    PersonalityRVQEncoder,
)


def _resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_encoder(cfg: dict[str, Any]) -> PersonalityRVQEncoder:
    rvq_cfg = PersonalityRVQConfig(**cfg["model"]["rvq"])
    return PersonalityRVQEncoder(rvq_cfg)


def _build_optimizer(params, cfg: dict[str, Any]) -> torch.optim.Optimizer:
    t = cfg["train"]
    name = t.get("optimizer", "adamw").lower()
    if name != "adamw":
        raise ValueError(f"unsupported optimizer: {name}")
    return torch.optim.AdamW(
        params, lr=float(t["lr"]), weight_decay=float(t.get("weight_decay", 0.0))
    )


def _compute_loss(
    info: dict[str, Any],
    x: torch.Tensor,
    encoder: PersonalityRVQEncoder,
    loss_cfg: dict[str, float],
) -> tuple[torch.Tensor, dict[str, float]]:
    """RVQ §5 loss — commitment 와 vq_loss 는 이미 모든 level 합."""
    recon = info["recon"]
    recon_loss = F.mse_loss(recon, x)
    commit_loss = info["commitment_loss"]
    vq_loss = info["vq_loss"]
    diversity = encoder.rvq.diversity_loss()
    usage_balance = encoder.rvq.usage_balance_loss(info["usage_per_level"])

    total = (
        float(loss_cfg["lambda_recon"]) * recon_loss
        + float(loss_cfg["lambda_commit"]) * commit_loss
        + float(loss_cfg["lambda_vq"]) * vq_loss
        + float(loss_cfg["lambda_diversity"]) * diversity
        + float(loss_cfg["lambda_usage_balance"]) * usage_balance
    )
    parts = {
        "loss/total": float(total.detach()),
        "loss/recon": float(recon_loss.detach()),
        "loss/commit": float(commit_loss.detach()),
        "loss/vq": float(vq_loss.detach()),
        "loss/diversity": float(diversity.detach()),
        "loss/usage_balance": float(usage_balance.detach()),
    }
    return total, parts


def _usage_health_rvq(
    rvq, num_levels: int, K_per_level: int
) -> dict[str, float]:
    """level 별 + 전체 codebook 건강성 metric.

    Args:
        rvq: `PersonalityRVQ` 인스턴스.
        num_levels: N.
        K_per_level: 각 level 의 codebook 크기.

    Returns:
        ``levelN_active_ratio``, ``levelN_min_usage_ratio``, ``levelN_perplexity``
        그리고 전체 평균 ``mean_active_ratio``, ``mean_perplexity``,
        ``min_active_ratio`` (worst level).
    """
    out: dict[str, float] = {}
    active_ratios = []
    perplexities = []
    min_ratios = []
    for i, layer in enumerate(rvq.layers):
        arr = layer.epoch_usage.detach().cpu().numpy().astype(np.float64)
        total = arr.sum()
        p = arr / max(total, 1.0)
        active = int((arr > 0).sum())
        H = float(entropy(p + 1e-12))
        perplex = float(np.exp(H))
        active_ratios.append(active / K_per_level)
        perplexities.append(perplex)
        min_ratios.append(float(p.min()))
        out[f"level{i}_active_codes"] = active
        out[f"level{i}_active_ratio"] = active / K_per_level
        out[f"level{i}_min_usage_ratio"] = float(p.min())
        out[f"level{i}_max_usage_ratio"] = float(p.max())
        out[f"level{i}_perplexity"] = perplex
    out["mean_active_ratio"] = float(np.mean(active_ratios))
    out["mean_perplexity"] = float(np.mean(perplexities))
    out["min_active_ratio"] = float(np.min(active_ratios))
    out["min_min_usage_ratio"] = float(np.min(min_ratios))
    return out


@torch.no_grad()
def _validate(
    encoder: PersonalityRVQEncoder,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    """val set 의 recon MSE + codebook 건강성."""
    encoder.eval()
    encoder.rvq.reset_epoch_usage()
    total_se = 0.0
    n_total = 0
    for batch in loader:
        x = batch["x"].to(device)
        out = encoder(x)
        se = (out.info["recon"] - x).pow(2).sum().item()
        total_se += se
        n_total += x.numel()
    val_recon = total_se / max(n_total, 1)
    health = _usage_health_rvq(
        encoder.rvq, encoder.rvq.num_levels, encoder.rvq.num_codes_per_level
    )
    health["val_recon_mse"] = val_recon
    encoder.train()
    return health


def _save_checkpoint(
    path: Path,
    encoder: PersonalityRVQEncoder,
    cfg: dict[str, Any],
    preprocessor_path: Path,
) -> None:
    """RVQ checkpoint — 단일 VQ 와 달리 codebook 이 level 별로 따로 저장된다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    codebook_per_level = [
        layer.codebook.detach().cpu() for layer in encoder.rvq.layers
    ]
    usage_per_level = [
        layer.epoch_usage.detach().cpu() for layer in encoder.rvq.layers
    ]
    torch.save(
        {
            "model": encoder.state_dict(),
            "config": {"rvq": asdict(encoder.rvq.config)},
            "full_config": cfg,
            "preprocessor": str(preprocessor_path),
            "trait_order": list(TRAIT_SHORT),
            "codebook_per_level": codebook_per_level,
            "code_usage_per_level": usage_per_level,
        },
        path,
    )


def _log(
    log_path: Path,
    record: dict[str, Any],
    wandb_run: Any | None = None,
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a") as f:
        f.write(json.dumps(record, default=float) + "\n")
    if wandb_run is not None:
        step = record.get("step")
        payload = {
            k: v
            for k, v in record.items()
            if k not in ("phase", "step") and isinstance(v, (int, float))
        }
        if "phase" in record:
            phase = record["phase"]
            payload = {f"{phase}/{k}": v for k, v in payload.items()}
        wandb_run.log(payload, step=int(step) if step is not None else None)


def _maybe_init_wandb(
    cfg: dict[str, Any], max_steps: int | None
) -> Any | None:
    if max_steps is not None:
        return None
    wcfg = cfg.get("wandb", {}) or {}
    if not wcfg.get("enable", False) or not _HAS_WANDB:
        return None
    run = wandb.init(
        project=wcfg.get("project", "personality_codebook"),
        entity=wcfg.get("entity"),
        name=wcfg.get("run_name"),
        tags=wcfg.get("tags", []),
        mode=wcfg.get("mode", "online"),
        config=cfg,
        reinit=True,
    )
    return run


def train(cfg: dict[str, Any], max_steps: int | None = None) -> dict[str, Any]:
    """RVQ 학습 메인 루프. 단일 VQ 와 동일 골격."""
    _set_seed(int(cfg.get("seed", 42)))
    device = _resolve_device(str(cfg.get("device", "auto")))
    wandb_run = _maybe_init_wandb(cfg, max_steps)

    data_cfg = cfg["data"]
    train_cfg = cfg["train"]
    loss_cfg = cfg["loss"]

    participants_csv = Path(data_cfg["participants_csv"])
    preprocessor_path = Path(data_cfg["preprocessor"])
    ckpt_dir = Path(train_cfg["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = ckpt_dir / "train_log.jsonl"
    if log_path.exists():
        log_path.unlink()

    df_valid = load_valid_frame(participants_csv)
    n = len(df_valid)
    train_idx, val_idx = deterministic_split(
        n, val_ratio=float(data_cfg.get("val_ratio", 0.1)), seed=int(cfg["seed"])
    )

    train_ds = PersonalityDataset(
        csv_path=participants_csv,
        preprocessor_path=preprocessor_path,
        noise_std=float(data_cfg.get("noise_std_train", 0.02)),
        indices=train_idx,
    )
    val_ds = PersonalityDataset(
        csv_path=participants_csv,
        preprocessor_path=preprocessor_path,
        noise_std=float(data_cfg.get("noise_std_val", 0.0)),
        indices=val_idx,
    )
    bs = int(data_cfg.get("batch_size", 32))
    train_loader = DataLoader(
        train_ds, batch_size=bs, shuffle=True,
        num_workers=int(data_cfg.get("num_workers", 0)), drop_last=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=bs, shuffle=False,
        num_workers=int(data_cfg.get("num_workers", 0)), drop_last=False,
    )

    encoder = _build_encoder(cfg).to(device)
    optimizer = _build_optimizer(encoder.parameters(), cfg)

    grad_clip = float(train_cfg.get("grad_clip", 0.0))
    log_every = int(train_cfg.get("log_every", 100))

    dead_cfg = train_cfg.get("dead_reset", {})
    dead_enable = bool(dead_cfg.get("enable", True))
    dead_start_epoch = int(dead_cfg.get("start_epoch", 5))
    buffer_size = int(dead_cfg.get("candidate_buffer_size", 1024))

    es_cfg = train_cfg.get("early_stopping", {})
    es_enable = bool(es_cfg.get("enable", True))
    patience = int(es_cfg.get("patience", 30))
    min_active_ratio = float(es_cfg.get("min_active_ratio", 0.5))

    num_levels = encoder.rvq.num_levels
    K_per_level = encoder.rvq.num_codes_per_level

    best_val = math.inf
    best_epoch = -1
    epochs_since_improve = 0
    global_step = 0

    epochs = int(train_cfg.get("epochs", 200))
    t_start = time.time()
    encoder.train()
    for epoch in range(epochs):
        encoder.rvq.reset_epoch_usage()
        # level 별 dead-reset 후보 buffer
        z_buffers: list[deque[torch.Tensor]] = [
            deque(maxlen=buffer_size) for _ in range(num_levels)
        ]
        err_buffer: deque[torch.Tensor] = deque(maxlen=buffer_size)

        agg = {
            "loss/total": 0.0, "loss/recon": 0.0, "loss/commit": 0.0,
            "loss/vq": 0.0, "loss/diversity": 0.0, "loss/usage_balance": 0.0,
        }
        n_batches = 0

        for batch in train_loader:
            x = batch["x"].to(device)
            out = encoder(x)
            loss, parts = _compute_loss(out.info, x, encoder, loss_cfg)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(encoder.parameters(), grad_clip)
            optimizer.step()

            with torch.no_grad():
                residuals = out.info["residuals_per_level"]
                per_sample_err = (out.info["recon"] - x).pow(2).mean(dim=-1)
                for i, res in enumerate(residuals):
                    for vec in res.detach():
                        z_buffers[i].append(vec.cpu())
                for err in per_sample_err.detach():
                    err_buffer.append(err.cpu())

            for k, v in parts.items():
                agg[k] += v
            n_batches += 1
            global_step += 1

            if log_every > 0 and global_step % log_every == 0:
                health = _usage_health_rvq(
                    encoder.rvq, num_levels, K_per_level
                )
                rec = {
                    "phase": "train_step",
                    "epoch": epoch,
                    "step": global_step,
                    **parts,
                    **{f"usage/{k}": v for k, v in health.items()},
                }
                _log(log_path, rec, wandb_run=wandb_run)

            if max_steps is not None and global_step >= max_steps:
                break

        for k in agg:
            agg[k] /= max(n_batches, 1)

        n_reset_list = [0] * num_levels
        if (
            dead_enable
            and epoch >= dead_start_epoch
            and len(z_buffers[0]) > 0
        ):
            candidates_per_level = [
                torch.stack(list(buf)).to(device) for buf in z_buffers
            ]
            errs = torch.stack(list(err_buffer)).to(device)
            n_reset_list = encoder.rvq.reset_dead_codes(
                candidates_per_level, errs
            )

        val_health = _validate(encoder, val_loader, device)
        train_health = _usage_health_rvq(
            encoder.rvq, num_levels, K_per_level
        )

        record = {
            "phase": "epoch",
            "epoch": epoch,
            "step": global_step,
            "elapsed_sec": round(time.time() - t_start, 2),
            "n_dead_reset_total": int(sum(n_reset_list)),
            **{
                f"n_dead_reset_level{i}": int(v)
                for i, v in enumerate(n_reset_list)
            },
            **{f"train_{k.replace('loss/', '')}": v for k, v in agg.items()},
            **{f"train_usage_{k}": v for k, v in train_health.items()},
            **{f"val_{k}": v for k, v in val_health.items()},
        }
        _log(log_path, record, wandb_run=wandb_run)
        print(
            f"[epoch {epoch:03d}] recon_t={agg['loss/recon']:.4f} "
            f"val_recon={val_health['val_recon_mse']:.4f} "
            f"mean_active={train_health['mean_active_ratio']:.2f} "
            f"min_active={train_health['min_active_ratio']:.2f} "
            f"mean_perplex={train_health['mean_perplexity']:.1f} "
            f"dead_reset={sum(n_reset_list)}"
        )

        _save_checkpoint(ckpt_dir / "latest.pt", encoder, cfg, preprocessor_path)

        val_recon = val_health["val_recon_mse"]
        is_healthy = val_health["min_active_ratio"] >= min_active_ratio
        if is_healthy and val_recon < best_val:
            best_val = val_recon
            best_epoch = epoch
            epochs_since_improve = 0
            _save_checkpoint(
                ckpt_dir / "best.pt", encoder, cfg, preprocessor_path
            )
        else:
            epochs_since_improve += 1

        if es_enable and epochs_since_improve >= patience:
            print(
                f"early stopping at epoch {epoch} "
                f"(no val_recon improvement for {patience} epochs)"
            )
            break
        if max_steps is not None and global_step >= max_steps:
            print(f"max_steps {max_steps} reached, stopping early")
            break

    summary = {
        "best_val_recon": best_val if math.isfinite(best_val) else None,
        "best_epoch": best_epoch,
        "total_epochs": epoch + 1,
        "total_steps": global_step,
        "checkpoint_dir": str(ckpt_dir),
        "num_levels": num_levels,
        "num_codes_per_level": K_per_level,
        "effective_codebook_size": K_per_level**num_levels,
    }
    (ckpt_dir / "train_summary.json").write_text(
        json.dumps(summary, indent=2)
    )
    print(json.dumps(summary, indent=2))

    if wandb_run is not None:
        wandb_run.summary.update(
            {k: v for k, v in summary.items() if isinstance(v, (int, float))}
        )
        wandb_run.finish()

    return summary


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", required=True)
    p.add_argument("--max_steps", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--run_name", default=None)
    p.add_argument("--checkpoint_dir", default=None)
    return p.parse_args()


if __name__ == "__main__":
    ns = _parse_args()
    with open(ns.config) as f:
        config = yaml.safe_load(f)
    if ns.seed is not None:
        config["seed"] = int(ns.seed)
    if ns.run_name is not None:
        config.setdefault("wandb", {})["run_name"] = ns.run_name
    if ns.checkpoint_dir is not None:
        config["train"]["checkpoint_dir"] = ns.checkpoint_dir
    train(config, max_steps=ns.max_steps)
