"""Compare continual-learning strategies for the full GatedProv model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

from continual import PhaseMetrics
from data import fingerprint_file

from experiments.common import (
    DEFAULT_CONFIG_PATH,
    apply_pilot_overrides,
    apply_quick_overrides,
    apply_smoke_overrides,
    execute_variant,
    load_config,
    load_experiment_data,
    persist_results,
    validate_experiment_config,
)
from experiments.run_state import ExperimentStatus, RunLock


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--all-smoke-variants", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--strategy", action="append", default=None)
    parser.add_argument(
        "--fusion-type",
        default="gatedprov",
        help="fusion baseline to evaluate (default: gatedprov)",
    )
    parser.add_argument("--max-phases", type=int, default=None)
    parser.add_argument("--input", default=None)
    parser.add_argument("--events-per-phase", type=int, default=None)
    parser.add_argument("--adaptation-label-ratio", type=float, default=None)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument(
        "--threshold-adapter",
        action="store_true",
        help=(
            "replace the prototype residual with guarded online threshold "
            "recalibration using only adaptation labels"
        ),
    )
    parser.add_argument(
        "--phase0-threshold-margin-mode",
        choices=("none", "probability_midpoint", "logit_midpoint"),
        default=None,
        help=(
            "place the Phase-0 threshold inside the same validation score "
            "cut without changing validation predictions"
        ),
    )
    parser.add_argument(
        "--phase0-init-checkpoint",
        default=None,
        help="reuse trained Phase-0 weights from a compatible frozen checkpoint",
    )
    parser.add_argument(
        "--transfer-init-checkpoint",
        default=None,
        help=(
            "initialize dataset-agnostic fusion parameters from "
            "another trained GatedProv checkpoint, then train target Phase-0"
        ),
    )
    parser.add_argument(
        "--transfer-classifier",
        action="store_true",
        help="also transfer classifier and auxiliary view heads",
    )
    parser.add_argument(
        "--transfer-classifier-only",
        action="store_true",
        help="transfer classifier and auxiliary view heads without fusion",
    )
    parser.add_argument(
        "--transfer-main-classifier",
        action="store_true",
        help="transfer fusion and the main classifier, excluding view heads",
    )
    parser.add_argument(
        "--transfer-strength",
        type=float,
        default=1.0,
        help="source-parameter interpolation strength in (0, 1]",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-checkpoint", action="store_true")
    parser.add_argument(
        "--force-unlock",
        action="store_true",
        help="remove a stale output lock after verifying no run is active",
    )
    invocation_argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(invocation_argv)

    config = load_config(args.config)
    if sum((args.smoke, args.quick, args.pilot)) > 1:
        parser.error("--smoke, --quick, and --pilot are mutually exclusive")
    if args.smoke:
        config = apply_smoke_overrides(config)
    elif args.quick:
        config = apply_quick_overrides(config)
    elif args.pilot:
        config = apply_pilot_overrides(config)
    if args.input is not None:
        config["data"]["input_path"] = args.input
        config["data"]["synthetic"]["enabled"] = False
    if args.events_per_phase is not None:
        if args.events_per_phase <= 0:
            parser.error("--events-per-phase must be positive")
        config["split"]["mode"] = "fixed_event_count"
        config["split"]["events_per_phase"] = args.events_per_phase
    if args.adaptation_label_ratio is not None:
        if not 0.0 < args.adaptation_label_ratio < 1.0:
            parser.error("--adaptation-label-ratio must be in (0, 1)")
        config["split"]["adaptation_label_ratio"] = args.adaptation_label_ratio
    if args.threshold_adapter:
        config["training"]["prototype_adapter_enabled"] = False
        config["training"]["recalibrate_threshold_on_adaptation"] = True
    if args.phase0_threshold_margin_mode is not None:
        config["evaluation"]["phase0_threshold_margin_mode"] = (
            args.phase0_threshold_margin_mode
        )
    if args.max_phases is not None and args.max_phases <= 0:
        parser.error("--max-phases must be positive")
    validate_experiment_config(
        config, formal=not (args.smoke or args.quick or args.pilot)
    )
    # The configured list defines the paper-facing default run. Historical
    # attention controls remain explicitly addressable for supplemental audit
    # without being added back to the default comparison.
    known_fusions = set(config["baselines"]["fusion"]) | {
        "standard_mha",
        "mha_adaptive_ffn",
    }
    if args.fusion_type not in known_fusions:
        parser.error("unknown fusion type: %s" % args.fusion_type)
    # ``run_continual`` evaluates one fusion at a time.  Persist the effective
    # override rather than leaving resolved_config.yaml at the base YAML value.
    config["model"]["fusion"]["type"] = str(args.fusion_type)
    output = Path(
        args.output_dir
        or str(Path(config["output"]["directory"]) / "continual")
    )
    checkpoint_config = config.get("checkpoint", {})
    checkpoint_enabled = bool(checkpoint_config.get("enabled", True))
    if args.no_checkpoint:
        checkpoint_enabled = False
    if args.resume and not checkpoint_enabled:
        parser.error("--resume requires checkpointing to be enabled")
    if args.resume and args.phase0_init_checkpoint is not None:
        parser.error("--resume and --phase0-init-checkpoint are mutually exclusive")
    if args.resume and args.transfer_init_checkpoint is not None:
        parser.error("--resume and --transfer-init-checkpoint are mutually exclusive")
    if (
        args.phase0_init_checkpoint is not None
        and args.transfer_init_checkpoint is not None
    ):
        parser.error("Phase-0 and transfer initialization are mutually exclusive")
    if (
        args.phase0_init_checkpoint is not None
        and not Path(args.phase0_init_checkpoint).is_file()
    ):
        parser.error("--phase0-init-checkpoint does not exist")
    if (
        args.transfer_init_checkpoint is not None
        and not Path(args.transfer_init_checkpoint).is_file()
    ):
        parser.error("--transfer-init-checkpoint does not exist")
    if args.transfer_classifier and args.transfer_init_checkpoint is None:
        parser.error("--transfer-classifier requires --transfer-init-checkpoint")
    if args.transfer_classifier_only and args.transfer_init_checkpoint is None:
        parser.error(
            "--transfer-classifier-only requires --transfer-init-checkpoint"
        )
    if args.transfer_main_classifier and args.transfer_init_checkpoint is None:
        parser.error(
            "--transfer-main-classifier requires --transfer-init-checkpoint"
        )
    if sum(
        (
            args.transfer_classifier,
            args.transfer_classifier_only,
            args.transfer_main_classifier,
        )
    ) > 1:
        parser.error("transfer component modes are mutually exclusive")
    if not 0.0 < args.transfer_strength <= 1.0:
        parser.error("--transfer-strength must be in (0, 1]")
    if args.transfer_strength != 1.0 and args.transfer_init_checkpoint is None:
        parser.error("--transfer-strength requires --transfer-init-checkpoint")
    checkpoint_directory = Path(
        args.checkpoint_dir
        or str(output / str(checkpoint_config.get("directory", "checkpoints")))
    )
    with RunLock(output / "run.lock", force=args.force_unlock):
        data = load_experiment_data(config)
        status = ExperimentStatus(output / "run_status.json", data.input_fingerprint)
        status.mark_running()
        strategies = list(config["baselines"]["continual"])
        if args.strategy is not None:
            unknown = set(args.strategy) - set(strategies)
            if unknown:
                parser.error("unknown strategies: %s" % sorted(unknown))
            strategies = list(dict.fromkeys(args.strategy))
        if args.smoke and not args.all_smoke_variants:
            strategies = ["prototype_distill"]
        records: list[PhaseMetrics] = []
        try:
            for seed in config["project"]["seeds"]:
                for strategy in strategies:
                    checkpoint_path = (
                        checkpoint_directory
                        / ("seed_%d__%s.pt" % (int(seed), str(strategy)))
                        if checkpoint_enabled
                        else None
                    )
                    checkpoint_text = (
                        None
                        if checkpoint_path is None
                        else str(checkpoint_path.resolve())
                    )
                    progress = {"phase": -1}
                    status.update_variant(
                        int(seed), str(strategy), "running", -1, checkpoint_text
                    )

                    def record_progress(
                        phase_id: int,
                        current_seed: int = int(seed),
                        current_strategy: str = str(strategy),
                        current_checkpoint: Optional[str] = checkpoint_text,
                    ) -> None:
                        progress["phase"] = int(phase_id)
                        status.update_variant(
                            current_seed,
                            current_strategy,
                            "running",
                            int(phase_id),
                            current_checkpoint,
                        )

                    artifacts = execute_variant(
                        config,
                        data,
                        seed=int(seed),
                        method=str(args.fusion_type),
                        strategy=str(strategy),
                        fusion_type=str(args.fusion_type),
                        checkpoint_path=(
                            None
                            if checkpoint_path is None
                            else str(checkpoint_path)
                        ),
                        resume=(
                            args.resume
                            and checkpoint_path is not None
                            and checkpoint_path.is_file()
                        ),
                        progress_callback=record_progress,
                        max_continual_phases=args.max_phases,
                        phase0_init_checkpoint=args.phase0_init_checkpoint,
                        transfer_init_checkpoint=args.transfer_init_checkpoint,
                        transfer_init_classifier=args.transfer_classifier,
                        transfer_init_classifier_only=args.transfer_classifier_only,
                        transfer_init_main_classifier=args.transfer_main_classifier,
                        transfer_init_strength=args.transfer_strength,
                    )
                    records.extend(artifacts.records)
                    status.update_variant(
                        int(seed),
                        str(strategy),
                        "completed",
                        progress["phase"],
                        checkpoint_text,
                    )
            persist_results(
                records,
                config,
                str(output),
                input_fingerprint=data.input_fingerprint,
                run_metadata={
                    "runner": "experiments.run_continual",
                    "argv": invocation_argv,
                    "fusion_type": str(args.fusion_type),
                    "strategies": list(strategies),
                    "max_continual_phases": args.max_phases,
                    "adaptation_label_ratio": float(
                        config["split"]["adaptation_label_ratio"]
                    ),
                    "checkpoint_enabled": checkpoint_enabled,
                    "resume": bool(args.resume),
                    "phase0_init_checkpoint": (
                        None
                        if args.phase0_init_checkpoint is None
                        else fingerprint_file(args.phase0_init_checkpoint)
                    ),
                    "transfer_init_checkpoint": (
                        None
                        if args.transfer_init_checkpoint is None
                        else fingerprint_file(args.transfer_init_checkpoint)
                    ),
                    "transfer_classifier": bool(args.transfer_classifier),
                    "transfer_classifier_only": bool(
                        args.transfer_classifier_only
                    ),
                    "transfer_main_classifier": bool(
                        args.transfer_main_classifier
                    ),
                    "transfer_strength": float(args.transfer_strength),
                },
            )
            status.mark_complete()
        except BaseException as error:
            status.mark_failed(repr(error))
            raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
