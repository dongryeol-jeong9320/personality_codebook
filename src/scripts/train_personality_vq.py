"""Personality VQ pretraining (`docs/personality_vq.md` §7 Phase C).

학습 데이터는 valid Big Five rows 만 사용한다. §3.1 의 preprocessor 는 별도
스크립트(``preprocess/fit_preprocessor.py``)로 미리 fit 해 두어야 한다.

기능:

- §5 loss: ``L_recon + λ_commit L_commit + λ_vq L_vq + λ_div L_div + λ_usage L_usage``
- §3.2 dynamic Gaussian noise (dataset 안에서 매 ``__getitem__`` 마다 새로 샘플링)
- §6 dead-code reset: epoch 말미에 ``epoch_usage < dead_code_threshold`` 인 code 를
  최근 batch 의 high-error sample latent 로 교체
- §7 checkpoint contract: ``model``, ``config``, ``preprocessor``, ``trait_order``,
  ``codebook_inverse_raw``, ``code_usage`` 를 함께 저장
- 단순 early stopping: val recon 이 ``patience`` 동안 갱신되지 않으면 종료. 단,
  ``min_active_ratio`` 미만의 collapse 상태는 best 후보에서 제외한다.
- WandB 연동: config 의 ``wandb.enable: true`` 일 때 step/epoch 별 metric 을
  ``train_step/*``, ``epoch/*`` prefix 로 자동 로깅한다. ``--max_steps`` 스모크 테스트
  에서는 wandb run 을 만들지 않는다.

사용 예::

    pixi run python -m scripts.train_personality_vq \\
        --config configs/personality_vq.yaml

스모크 테스트::

    pixi run python -m scripts.train_personality_vq \\
        --config configs/personality_vq.yaml --max_steps 10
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
from models.personality_vq import (
    PersonalityContinuousConfig,
    PersonalityEncoder,
    PersonalityVQConfig,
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


def _build_encoder(cfg: dict[str, Any]) -> PersonalityEncoder:
    vq_cfg = PersonalityVQConfig(**cfg["model"]["vq"])
    res_cfg = PersonalityContinuousConfig(**cfg["model"]["residual"])
    return PersonalityEncoder(vq_cfg, res_cfg)


def _build_optimizer(
    params, cfg: dict[str, Any]
) -> torch.optim.Optimizer:
    train_cfg = cfg["train"]
    name = train_cfg.get("optimizer", "adamw").lower()
    if name != "adamw":
        raise ValueError(f"unsupported optimizer: {name}")
    return torch.optim.AdamW(
        params,
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
    )


def _compute_loss(
    info: dict[str, torch.Tensor],
    x: torch.Tensor,
    encoder: PersonalityEncoder,
    loss_cfg: dict[str, float],
) -> tuple[torch.Tensor, dict[str, float]]:
    """§5 의 모든 항을 합산해 총 loss 와 항별 스칼라 dict 를 반환한다."""
    recon = info["recon"]
    recon_loss = F.mse_loss(recon, x)
    commit_loss = info["commitment_loss"]
    vq_loss = info["vq_loss"]
    diversity = encoder.vq.diversity_loss()
    usage_balance = encoder.vq.usage_balance_loss(info["usage"])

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


def _usage_health(
    usage: torch.Tensor, num_codes: int
) -> dict[str, float]:
    """epoch_usage 벡터에서 §6 모니터링 metric 을 계산한다."""
    arr = usage.detach().cpu().numpy().astype(np.float64)
    total = arr.sum()
    p = arr / max(total, 1.0)
    active = int((arr > 0).sum())
    H = float(entropy(p + 1e-12))
    perplex = float(np.exp(H))
    return {
        "active_codes": active,
        "active_ratio": active / num_codes,
        "min_usage_ratio": float(p.min()),
        "max_usage_ratio": float(p.max()),
        "perplexity": perplex,
    }


@torch.no_grad()
def _validate(
    encoder: PersonalityEncoder,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    """val set 에서 recon MSE 와 usage 통계를 계산한다.

    eval 모드에서 ``_accumulate_usage`` 는 epoch_usage 버퍼를 건드리지 않으므로,
    val 통계는 forward 출력의 indices 로 별도 카운트한다. (train epoch_usage 를
    오염시키지 않으려는 의도이기도 하다.)
    """
    encoder.eval()
    K = encoder.vq.num_codes
    val_usage = torch.zeros(K, dtype=torch.float64, device=device)
    total_se = 0.0
    n_total = 0
    for batch in loader:
        x = batch["x"].to(device)
        out = encoder(x)
        se = (out.info["recon"] - x).pow(2).sum().item()
        total_se += se
        n_total += x.numel()
        val_usage += torch.bincount(
            out.info["indices"], minlength=K
        ).to(val_usage.dtype)
    val_recon = total_se / max(n_total, 1)
    health = _usage_health(val_usage, K)
    health["val_recon_mse"] = val_recon
    encoder.train()
    return health


def _raw_centroids(
    encoder: PersonalityEncoder,
    preprocessor,
    device: torch.device,
) -> torch.Tensor:
    """codebook → decoder → inverse_transform 으로 raw `[1, 5]` centroid 를 만든다."""
    with torch.no_grad():
        recon = encoder.vq.decoder(encoder.vq.codebook).cpu().numpy()
    if hasattr(preprocessor, "inverse_transform"):
        recon = preprocessor.inverse_transform(recon)
    recon = np.clip(recon, 1.0, 5.0)
    return torch.from_numpy(recon.astype(np.float32))


def _save_checkpoint(
    path: Path,
    encoder: PersonalityEncoder,
    cfg: dict[str, Any],
    preprocessor_path: Path,
    code_usage: torch.Tensor,
    raw_centroids: torch.Tensor,
) -> None:
    """§7 의 checkpoint 계약을 그대로 따르는 ``.pt`` 를 저장한다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": encoder.state_dict(),
            "config": {
                "vq": asdict(encoder.vq.config),
                "residual": asdict(encoder.residual.config),
            },
            "full_config": cfg,
            "preprocessor": str(preprocessor_path),
            "trait_order": list(TRAIT_SHORT),
            "codebook_inverse_raw": raw_centroids,
            "code_usage": code_usage.detach().cpu(),
        },
        path,
    )


def _log(
    log_path: Path,
    record: dict[str, Any],
    wandb_run: Any | None = None,
) -> None:
    """JSON-lines 로 한 줄 append 하고, wandb run 이 있으면 같은 metric 을 보낸다."""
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
            # train_step / epoch 를 별도 prefix 로 분리해 차트가 섞이지 않게 한다.
            phase = record["phase"]
            payload = {f"{phase}/{k}": v for k, v in payload.items()}
        wandb_run.log(payload, step=int(step) if step is not None else None)


def _maybe_init_wandb(
    cfg: dict[str, Any], max_steps: int | None
) -> Any | None:
    """config 의 ``wandb`` 섹션에 따라 run 을 초기화한다. 비활성화/스모크 모드면 None."""
    if max_steps is not None:
        return None  # 스모크 테스트에서는 wandb run 을 만들지 않는다
    wcfg = cfg.get("wandb", {}) or {}
    if not wcfg.get("enable", False):
        return None
    if not _HAS_WANDB:
        print("[wandb] wandb 패키지를 찾을 수 없어 비활성화한다.")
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
    """학습 메인 루프.

    Args:
        cfg: 파싱된 YAML config dict.
        max_steps: ``None`` 이면 ``cfg.train.epochs`` 만큼 학습한다. 양수면 해당
            step 수만큼만 돌고 종료한다(§11 스모크 테스트용).

    Returns:
        학습 종료 시점의 요약 dict (best metric, epoch 등).
    """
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
    # 새 학습이면 로그 초기화.
    if log_path.exists():
        log_path.unlink()

    # 1) train/val split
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
    train_loader = DataLoader(
        train_ds,
        batch_size=int(data_cfg.get("batch_size", 256)),
        shuffle=True,
        num_workers=int(data_cfg.get("num_workers", 0)),
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(data_cfg.get("batch_size", 256)),
        shuffle=False,
        num_workers=int(data_cfg.get("num_workers", 0)),
        drop_last=False,
    )

    # 2) model / optim
    encoder = _build_encoder(cfg).to(device)
    optimizer = _build_optimizer(encoder.parameters(), cfg)

    grad_clip = float(train_cfg.get("grad_clip", 0.0))
    log_every = int(train_cfg.get("log_every", 50))

    dead_cfg = train_cfg.get("dead_reset", {})
    dead_enable = bool(dead_cfg.get("enable", True))
    dead_start_epoch = int(dead_cfg.get("start_epoch", 5))
    buffer_size = int(dead_cfg.get("candidate_buffer_size", 1024))

    es_cfg = train_cfg.get("early_stopping", {})
    es_enable = bool(es_cfg.get("enable", True))
    patience = int(es_cfg.get("patience", 30))
    min_active_ratio = float(es_cfg.get("min_active_ratio", 0.5))

    preprocessor = joblib.load(preprocessor_path)

    best_val = math.inf
    best_epoch = -1
    epochs_since_improve = 0
    global_step = 0
    summary: dict[str, Any] = {}

    epochs = int(train_cfg.get("epochs", 200))
    t_start = time.time()
    encoder.train()
    for epoch in range(epochs):
        encoder.vq.reset_epoch_usage()
        z_buffer: deque[torch.Tensor] = deque(maxlen=buffer_size)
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

            # dead-code reset 후보 버퍼: 표준화 입력 자체를 latent 후보로 쓰는 게
            # 아니라, 현재 encoder 의 z_e 와 sample-wise recon error 를 저장한다.
            with torch.no_grad():
                z_e = out.info["z_discrete"].detach()
                # straight-through 가 적용된 z 라 그대로 써도 되지만, EMA 갱신과
                # 일관성을 위해 encoder 출력(즉 z_e)을 다시 뽑는 게 가장 깨끗하다.
                z_e = encoder.vq.encoder(x).detach()
                per_sample_err = (out.info["recon"] - x).pow(2).mean(dim=-1)
                for vec, err in zip(z_e, per_sample_err):
                    z_buffer.append(vec.cpu())
                    err_buffer.append(err.cpu())

            for k, v in parts.items():
                agg[k] += v
            n_batches += 1
            global_step += 1

            if log_every > 0 and global_step % log_every == 0:
                health = _usage_health(
                    encoder.vq.epoch_usage, encoder.vq.num_codes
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

        # epoch 단위 평균
        for k in agg:
            agg[k] /= max(n_batches, 1)

        # dead-code reset (warmup 후)
        n_reset = 0
        if dead_enable and epoch >= dead_start_epoch and len(z_buffer) > 0:
            cand = torch.stack(list(z_buffer)).to(device)
            errs = torch.stack(list(err_buffer)).to(device)
            n_reset = encoder.vq.reset_dead_codes(cand, errs)

        # train epoch_usage 를 validate() 가 reset 하기 전에 snapshot.
        # eval 모드에서는 _accumulate_usage 가 누적을 건너뛰므로,
        # 이 시점이 train 분포를 그대로 담은 유일한 시점이다.
        train_usage_snapshot = encoder.vq.epoch_usage.detach().clone()

        # validation
        val_health = _validate(encoder, val_loader, device)
        train_health = _usage_health(
            train_usage_snapshot, encoder.vq.num_codes
        )

        record = {
            "phase": "epoch",
            "epoch": epoch,
            "step": global_step,
            "elapsed_sec": round(time.time() - t_start, 2),
            "n_dead_reset": int(n_reset),
            **{f"train_{k.replace('loss/', '')}": v for k, v in agg.items()},
            **{f"train_usage_{k}": v for k, v in train_health.items()},
            **{f"val_{k}": v for k, v in val_health.items()},
        }
        _log(log_path, record, wandb_run=wandb_run)
        print(
            f"[epoch {epoch:03d}] recon_t={agg['loss/recon']:.4f} "
            f"val_recon={val_health['val_recon_mse']:.4f} "
            f"active={train_health['active_ratio']:.2f} "
            f"perplex={train_health['perplexity']:.1f} "
            f"dead_reset={n_reset}"
        )

        # latest checkpoint 항상 저장
        raw_c = _raw_centroids(encoder, preprocessor, device)
        _save_checkpoint(
            ckpt_dir / "latest.pt",
            encoder,
            cfg,
            preprocessor_path,
            train_usage_snapshot,
            raw_c,
        )

        # best 후보 판정: collapse 상태는 채택하지 않는다.
        val_recon = val_health["val_recon_mse"]
        is_healthy = val_health["active_ratio"] >= min_active_ratio
        if is_healthy and val_recon < best_val:
            best_val = val_recon
            best_epoch = epoch
            epochs_since_improve = 0
            _save_checkpoint(
                ckpt_dir / "best.pt",
                encoder,
                cfg,
                preprocessor_path,
                encoder.vq.epoch_usage,
                raw_c,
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
    }
    (ckpt_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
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
    p.add_argument(
        "--max_steps",
        type=int,
        default=None,
        help="스모크 테스트용: 지정 step 수에 도달하면 즉시 종료.",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="config 의 seed 를 override (seed stability ablation 용).",
    )
    p.add_argument(
        "--run_name",
        default=None,
        help="config 의 wandb.run_name 을 override.",
    )
    p.add_argument(
        "--checkpoint_dir",
        default=None,
        help="config 의 train.checkpoint_dir 을 override.",
    )
    p.add_argument(
        "--num_codes",
        type=int,
        default=None,
        help="config 의 model.vq.num_codes 를 override (K 스윕 용).",
    )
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
    if ns.num_codes is not None:
        config["model"]["vq"]["num_codes"] = int(ns.num_codes)
    train(config, max_steps=ns.max_steps)
