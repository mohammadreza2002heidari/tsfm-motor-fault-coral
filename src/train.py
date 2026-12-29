#!/usr/bin/env python3
"""Train the frozen-TSFM + Time-Frequency Fusion + CORAL + Linear Head pipeline.

Follows configs/base.yaml and data/schema.json strictly:
  1. Deterministic seeding across Python, NumPy, and PyTorch.
  2. Canonical (N, C, 512) window loading for source and target domains.
  3. Frozen TSFM feature extraction on Time and interpolated |rFFT| branches.
  4. Stratified few-shot sampling of labeled source embeddings.
  5. Per-domain StandardScaler + concatenation + explicit CORAL alignment.
  6. LogisticRegression fit on aligned source features and artifact export.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from src.models.backbones import build_frozen_backbone
from src.models.classifier import LinearFaultClassifier
from src.models.coral import CoralAligner
from src.preprocessing.datasets import (
    align_target_labels,
    load_dataset_domain,
    sample_few_shot_indices,
)
from src.preprocessing.transforms import DualDomainFusionScaler
from src.utils import (
    load_data_schema,
    load_yaml_config,
    set_deterministic_seed,
)


def train_single_run(
    cfg: dict[str, Any],
    schema: dict[str, Any],
    seed: int,
    backbone_override: str | None = None,
    source_override: str | None = None,
    target_override: str | None = None,
    fraction_override: float | None = None,
    disable_coral: bool = False,
    device: str | None = None,
) -> dict[str, Any]:
    """Execute one deterministic cross-domain training run and return bundle."""
    set_deterministic_seed(seed, deterministic_torch=bool(cfg.get("deterministic", True)))

    dcfg = cfg["dataset"]
    pcfg = cfg["preprocessing"]
    bcfg = dict(cfg["backbone"])
    acfg = cfg["alignment"]
    ccfg = cfg["classifier"]

    if backbone_override:
        bcfg["name"] = backbone_override
    dataset_name = str(dcfg["name"])
    source_domain = source_override or str(dcfg["source_domain"])
    target_domain = target_override or str(dcfg["target_domain"])
    label_fraction = float(fraction_override if fraction_override is not None else dcfg["label_fraction"])

    src_split = load_dataset_domain(
        dataset_name=dataset_name,
        domain_key=source_domain,
        schema=schema,
        pmsm_test_size=float(dcfg.get("pmsm_test_size", 0.2)),
        split_seed=int(cfg["seed"]),
    )
    tgt_split = load_dataset_domain(
        dataset_name=dataset_name,
        domain_key=target_domain,
        schema=schema,
        pmsm_test_size=float(dcfg.get("pmsm_test_size", 0.2)),
        split_seed=int(cfg["seed"]),
    )

    if source_domain == target_domain:
        X_tgt_eval = tgt_split.X_test
        y_tgt_eval = tgt_split.y_test
    else:
        y_tgt_eval, mask = align_target_labels(tgt_split.y_test, src_split.labels, tgt_split.labels)
        X_tgt_eval = tgt_split.X_test[mask]

    backbone = build_frozen_backbone(bcfg, device=device)

    t0 = time.perf_counter()
    z_src_time, z_src_fft = backbone.extract_dual_domain(
        src_split.X_train,
        use_time=bool(pcfg["use_time"]),
        use_fft=bool(pcfg["use_fft"]),
        fft_target_length=int(pcfg["fft_target_length"]),
    )
    z_tgt_time, z_tgt_fft = backbone.extract_dual_domain(
        X_tgt_eval,
        use_time=bool(pcfg["use_time"]),
        use_fft=bool(pcfg["use_fft"]),
        fft_target_length=int(pcfg["fft_target_length"]),
    )
    extraction_sec = round(time.perf_counter() - t0, 3)

    few_shot_idx = sample_few_shot_indices(src_split.y_train, fraction=label_fraction, seed=seed)
    z_src_time_sub = z_src_time[few_shot_idx] if z_src_time is not None else None
    z_src_fft_sub = z_src_fft[few_shot_idx] if z_src_fft is not None else None
    y_src_sub = src_split.y_train[few_shot_idx]

    fusion = DualDomainFusionScaler(
        use_time=bool(pcfg["use_time"]),
        use_fft=bool(pcfg["use_fft"]),
        per_domain_standard_scaler=bool(pcfg["per_domain_standard_scaler"]),
    )
    Xs_scaled, Xt_scaled, src_scaler, tgt_scaler = fusion.fit_transform_domains(
        z_src_time=z_src_time_sub,
        z_src_fft=z_src_fft_sub,
        z_tgt_time=z_tgt_time,
        z_tgt_fft=z_tgt_fft,
    )

    coral = CoralAligner(
        enabled=bool(acfg["enabled"]) and not disable_coral,
        reg=float(acfg["reg"]),
        min_eigval=float(acfg["min_eigval"]),
    )
    Xs_aligned = coral.fit_transform(Xs_scaled, Xt_scaled)

    clf = LinearFaultClassifier(
        max_iter=int(ccfg["max_iter"]),
        C=float(ccfg.get("C", 1.0)),
        class_weight=ccfg.get("class_weight"),
        random_state=seed,
    )
    clf.fit(Xs_aligned, y_src_sub)

    return {
        "classifier": clf,
        "src_scaler": src_scaler,
        "tgt_scaler": tgt_scaler,
        "coral": coral,
        "Xt_scaled": Xt_scaled,
        "y_target": y_tgt_eval,
        "labels": src_split.labels,
        "meta": {
            "dataset": dataset_name,
            "backbone": bcfg["name"],
            "backbone_frozen": backbone.is_frozen,
            "source_domain": source_domain,
            "target_domain": target_domain,
            "label_fraction": label_fraction,
            "n_labeled_source": int(len(few_shot_idx)),
            "n_target_eval": int(len(y_tgt_eval)),
            "feature_dim": int(Xs_aligned.shape[1]),
            "seed": seed,
            "coral_enabled": coral.enabled,
            "coral_reg": coral.reg,
            "coral_dist_before": round(float(coral.distance_before_ or 0.0), 6),
            "coral_dist_after": round(float(coral.distance_after_ or 0.0), 6),
            "extraction_seconds": extraction_sec,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train frozen-TSFM + Time-FFT + CORAL fault diagnosis model.")
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--backbone", choices=["mantisv2", "moment"], default=None)
    parser.add_argument("--source-domain", type=str, default=None)
    parser.add_argument("--target-domain", type=str, default=None)
    parser.add_argument("--label-fraction", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--disable-coral", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    schema = load_data_schema(cfg["schema_path"])
    seed = int(args.seed if args.seed is not None else cfg["seed"])

    bundle = train_single_run(
        cfg=cfg,
        schema=schema,
        seed=seed,
        backbone_override=args.backbone,
        source_override=args.source_domain,
        target_override=args.target_domain,
        fraction_override=args.label_fraction,
        disable_coral=args.disable_coral,
    )

    out_dir = args.output_dir or Path(cfg["artifacts"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = bundle["meta"]
    run_tag = f"{meta['dataset']}_{meta['backbone']}_{meta['source_domain']}_to_{meta['target_domain']}_s{seed}"
    bundle_path = out_dir / f"{run_tag}.joblib"
    joblib.dump(bundle, bundle_path)

    print(f"Saved trained artifact bundle to: {bundle_path}")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
