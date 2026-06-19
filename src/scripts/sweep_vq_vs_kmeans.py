"""Hyperparameter sweep — K=32 VQ 가 K-Means k=32 를 outperform 하는 설정 탐색.

각 trial 은 ``configs/personality_vq.yaml`` 을 base 로 잡고 dot-path override 만
적용한 뒤 200 epoch 학습한다. K 는 32 로 고정. 학습 끝나면 best.pt 를 load 해
``ClusterReport.metric_row()`` 형식으로 결과 한 행을 만들고, K-Means k=32 baseline
한 행을 함께 표로 출력한다.

사용 예::

    pixi run python -m scripts.sweep_vq_vs_kmeans

산출물: ``reports/personality_vq/sweep/sweep_results.csv|json``.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml

from eval.compare_kmeans import fit_kmeans_report, vq_report
from eval.visualize_codebook import _load_valid_big5, build_snapshot
from scripts.train_personality_vq import train


_WINNING = {
    "model.vq.ema_decay": 0.95,
    "model.vq.commitment_beta": 0.5,
    "model.vq.code_dim": 32,
    "model.vq.hidden_dim": 128,
    "model.residual.residual_dim": 32,
    "model.residual.hidden_dim": 128,
}

# Round 4 — winning config (ema_fast_beta05_bigger) 를 K ∈ {8, 16, 32, 64} 에서 비교
TRIALS: list[dict[str, Any]] = [
    {
        "name": f"winning_k{K}",
        "override": {**_WINNING, "model.vq.num_codes": K},
    }
    for K in (8, 16, 32, 64)
]


def _apply_override(cfg: dict, dotted_key: str, value: Any) -> None:
    parts = dotted_key.split(".")
    d = cfg
    for p in parts[:-1]:
        d = d[p]
    d[parts[-1]] = value


def _run_trial(
    name: str, base_cfg: dict, overrides: dict[str, Any], pp, X_raw, X_t
) -> dict[str, Any]:
    cfg = copy.deepcopy(base_cfg)
    for k, v in overrides.items():
        _apply_override(cfg, k, v)
    ckpt_dir = f"/tmp/sweep/{name}"
    cfg["train"]["checkpoint_dir"] = ckpt_dir
    cfg["train"]["log_every"] = 100  # step-level chart 도 wandb 로 보낸다
    wcfg = cfg.setdefault("wandb", {})
    wcfg["enable"] = True
    wcfg["run_name"] = f"sweep_{name}"
    wcfg["tags"] = ["sweep", "k32", "bs32"]
    # wandb run summary 에 trial override 를 함께 남긴다.
    cfg["sweep_override"] = overrides
    print(f"\n=== Trial: {name}  overrides={overrides} ===", flush=True)
    summary = train(cfg)

    ckpt_path = Path(ckpt_dir) / "best.pt"
    if not ckpt_path.exists():
        ckpt_path = Path(ckpt_dir) / "latest.pt"
    snapshot = build_snapshot(
        checkpoint_path=ckpt_path,
        participants_csv=Path(base_cfg["data"]["participants_csv"]),
        preprocessor_path=Path(base_cfg["data"]["preprocessor"]),
    )
    rep = vq_report(snapshot, X_t, X_raw)
    return {
        "trial": name,
        **rep.metric_row(),
        "best_val_recon": (
            round(summary["best_val_recon"], 5)
            if summary["best_val_recon"] is not None
            else None
        ),
        "best_epoch": summary["best_epoch"],
        "total_epochs": summary["total_epochs"],
    }


def main() -> None:
    base_cfg = yaml.safe_load(open("configs/personality_vq.yaml"))

    pp_path = base_cfg["data"]["preprocessor"]
    csv_path = base_cfg["data"]["participants_csv"]
    pp = joblib.load(pp_path)
    X_raw = _load_valid_big5(Path(csv_path))
    X_t = pp.transform(X_raw).astype(np.float32)

    # 각 trial 에서 사용하는 K 마다 K-Means baseline 을 fit 한다.
    trial_ks = {
        int(t["override"].get("model.vq.num_codes", 32)) for t in TRIALS
    }
    km_reports: dict[int, Any] = {}
    rows: list[dict[str, Any]] = []
    for K in sorted(trial_ks):
        km_rep = fit_kmeans_report(
            X_transformed=X_t,
            X_raw=X_raw,
            raw_inverse_fn=pp.inverse_transform,
            K=K,
            n_copies=5,
            noise_std=0.02,
            seed=42,
        )
        km_reports[K] = km_rep
        rows.append(
            {
                "trial": f"kmeans_k{K}_ref",
                **km_rep.metric_row(),
                "best_val_recon": None,
                "best_epoch": None,
                "total_epochs": None,
            }
        )

    out_dir = Path("reports/personality_vq/sweep")
    out_dir.mkdir(parents=True, exist_ok=True)
    for t in TRIALS:
        try:
            row = _run_trial(t["name"], base_cfg, t["override"], pp, X_raw, X_t)
            rows.append(row)
        except Exception as e:  # noqa: BLE001 — trial failure는 다음으로 넘어간다
            print(f"!! Trial {t['name']} failed: {e}", flush=True)
            rows.append({"trial": t["name"], "error": str(e)})
        pd.DataFrame(rows).to_csv(out_dir / "sweep_results.csv", index=False)
        (out_dir / "sweep_results.json").write_text(json.dumps(rows, indent=2))

    df = pd.DataFrame(rows)
    print("\n=== FINAL SWEEP TABLE ===")
    print(df.to_string(index=False))

    print("\n=== Per-K head-to-head (VQ winning vs K-Means) ===")
    cols = [
        "trial",
        "K",
        "silhouette",
        "recon_mse_raw",
        "perplexity",
        "min_usage_ratio",
        "within_cluster_var",
        "between_centroid_dist",
    ]
    for K, km_rep in km_reports.items():
        sub = df[df["K"] == K]
        print(f"\n-- K = {K} --")
        print(sub[cols].to_string(index=False))
        vq_rows = sub[sub["kind"] == "vq"]
        for _, r in vq_rows.iterrows():
            sil_win = float(r["silhouette"]) > km_rep.silhouette
            recon_win = float(r["recon_mse_raw"]) < km_rep.recon_mse_raw
            verdict = (
                "BOTH ✓✓" if sil_win and recon_win
                else "sil only ✓" if sil_win
                else "recon only ✓" if recon_win
                else "neither ✗"
            )
            print(
                f"   {r['trial']}: silhouette {'>' if sil_win else '<='} "
                f"K-Means, recon_raw {'<' if recon_win else '>='} K-Means  "
                f"→ {verdict}"
            )


if __name__ == "__main__":
    main()
