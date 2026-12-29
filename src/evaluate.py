#!/usr/bin/env python3
"""Evaluate saved model bundles or run multi-seed few-shot cross-load benchmarks."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from src.train import train_single_run
from src.utils import load_data_schema, load_yaml_config, validate_seeds

CWRU_SIX_CROSS_LOAD_TASKS: list[tuple[str, str]] = [
    ("0HP", "1HP"),
    ("0HP", "2HP"),
    ("0HP", "3HP"),
    ("3HP", "0HP"),
    ("3HP", "1HP"),
    ("3HP", "2HP"),
]


def evaluate_bundle(bundle: dict[str, Any]) -> dict[str, Any]:
    """Evaluate a trained artifact bundle returned by src/train.py."""
    clf = bundle["classifier"]
    metrics = clf.evaluate(
        bundle["Xt_scaled"],
        bundle["y_target"],
        target_names=bundle["labels"],
    )
    return {
        "meta": bundle["meta"],
        "accuracy_pct": metrics["accuracy_pct"],
        "macro_f1": metrics["macro_f1"],
        "weighted_f1": metrics["weighted_f1"],
        "classification_report": metrics["classification_report"],
    }


def evaluate_multiseed_task(
    cfg: dict[str, Any],
    schema: dict[str, Any],
    seeds: list[int],
    backbone_override: str | None = None,
    source_domain: str | None = None,
    target_domain: str | None = None,
    label_fraction: float | None = None,
    disable_coral: bool = False,
) -> dict[str, Any]:
    """Run deterministic multi-seed evaluation and aggregate mean ± std."""
    accs: list[float] = []
    macro_f1s: list[float] = []
    dist_before: list[float] = []
    dist_after: list[float] = []
    per_seed: dict[str, float] = {}

    for seed in seeds:
        bundle = train_single_run(
            cfg=cfg,
            schema=schema,
            seed=seed,
            backbone_override=backbone_override,
            source_override=source_domain,
            target_override=target_domain,
            fraction_override=label_fraction,
            disable_coral=disable_coral,
        )
        res = evaluate_bundle(bundle)
        accs.append(res["accuracy_pct"])
        macro_f1s.append(res["macro_f1"])
        dist_before.append(bundle["meta"]["coral_dist_before"])
        dist_after.append(bundle["meta"]["coral_dist_after"])
        per_seed[str(seed)] = res["accuracy_pct"]

    return {
        "dataset": cfg["dataset"]["name"],
        "backbone": backbone_override or cfg["backbone"]["name"],
        "task": f"{source_domain or cfg['dataset']['source_domain']}->{target_domain or cfg['dataset']['target_domain']}",
        "label_fraction": label_fraction if label_fraction is not None else cfg["dataset"]["label_fraction"],
        "coral_enabled": bool(cfg["alignment"]["enabled"]) and not disable_coral,
        "accuracy_mean": round(float(np.mean(accs)), 2),
        "accuracy_std": round(float(np.std(accs)), 2),
        "macro_f1_mean": round(float(np.mean(macro_f1s)), 4),
        "coral_dist_before_mean": round(float(np.mean(dist_before)), 6),
        "coral_dist_after_mean": round(float(np.mean(dist_after)), 6),
        "per_seed_accuracy": per_seed,
    }


def save_summary(rows: list[dict[str, Any]], output_stem: Path) -> None:
    """Save aggregated evaluation rows as JSON and CSV."""
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    with output_stem.with_suffix(".json").open("w", encoding="utf-8") as jf:
        json.dump(rows, jf, indent=2)

    if rows:
        flat_keys = [k for k in rows[0].keys() if k != "per_seed_accuracy"]
        with output_stem.with_suffix(".csv").open("w", encoding="utf-8", newline="") as cf:
            writer = csv.DictWriter(cf, fieldnames=flat_keys)
            writer.writeheader()
            for r in rows:
                writer.writerow({k: r[k] for k in flat_keys})


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate saved bundle or run multi-seed cross-load evaluation.")
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to a .joblib bundle produced by src/train.py")
    parser.add_argument("--backbone", choices=["mantisv2", "moment"], default=None)
    parser.add_argument("--source-domain", type=str, default=None)
    parser.add_argument("--target-domain", type=str, default=None)
    parser.add_argument("--label-fraction", type=float, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--all-cwru-tasks", action="store_true", help="Evaluate all 6 CWRU cross-load tasks")
    parser.add_argument("--disable-coral", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("artifacts/eval_summary"))
    args = parser.parse_args()

    if args.checkpoint is not None:
        bundle = joblib.load(args.checkpoint)
        result = evaluate_bundle(bundle)
        print(json.dumps({k: v for k, v in result.items() if k != "classification_report"}, indent=2))
        return

    cfg = load_yaml_config(args.config)
    schema = load_data_schema(cfg["schema_path"])
    seeds = validate_seeds(args.seeds if args.seeds is not None else cfg["seeds"])

    tasks = (
        CWRU_SIX_CROSS_LOAD_TASKS
        if args.all_cwru_tasks
        else [(args.source_domain or cfg["dataset"]["source_domain"], args.target_domain or cfg["dataset"]["target_domain"])]
    )

    rows = [
        evaluate_multiseed_task(
            cfg=cfg,
            schema=schema,
            seeds=seeds,
            backbone_override=args.backbone,
            source_domain=src,
            target_domain=tgt,
            label_fraction=args.label_fraction,
            disable_coral=args.disable_coral,
        )
        for src, tgt in tasks
    ]

    save_summary(rows, args.output)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
