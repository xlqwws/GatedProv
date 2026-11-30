"""Run GatedProv view, gate, feedforward, and distillation ablations."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

from continual import PhaseMetrics

from experiments.common import (
    DEFAULT_CONFIG_PATH,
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
    parser.add_argument("--input", default=None)
    parser.add_argument("--events-per-phase", type=int, default=None)
    parser.add_argument("--max-phases", type=int, default=None)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument(
        "--ablation",
        action="append",
        default=None,
        help="run only the selected configured ablation; repeat as needed",
    )
    parser.add_argument(
        "--phase0-init-checkpoint",
        default=None,
        help="reuse a frozen Phase-0 checkpoint for intervention ablations",
    )
    parser.add_argument(
        "--compatible-phase0-init",
        action="store_true",
        help=(
            "load the exact target-key subset from the Phase-0 source and "
            "reinitialize the optimizer; intended for component interventions"
        ),
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-checkpoint", action="store_true")
    parser.add_argument("--force-unlock", action="store_true")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    if args.smoke:
        config = apply_smoke_overrides(config)
    if args.input is not None:
        config["data"]["input_path"] = args.input
        config["data"]["synthetic"]["enabled"] = False
    if args.events_per_phase is not None:
        if args.events_per_phase <= 0:
            parser.error("--events-per-phase must be positive")
        config["split"]["mode"] = "fixed_event_count"
        config["split"]["events_per_phase"] = args.events_per_phase
    if args.max_phases is not None and args.max_phases <= 0:
        parser.error("--max-phases must be positive")
    validate_experiment_config(config, formal=not args.smoke)
    output = Path(
        args.output_dir
        or str(Path(config["output"]["directory"]) / "ablation")
    )
    checkpoint_config = config.get("checkpoint", {})
    checkpoint_enabled = bool(checkpoint_config.get("enabled", True))
    if args.no_checkpoint:
        checkpoint_enabled = False
    if args.resume and not checkpoint_enabled:
        parser.error("--resume requires checkpointing to be enabled")
    if args.resume and args.phase0_init_checkpoint is not None:
        parser.error("--resume and --phase0-init-checkpoint are mutually exclusive")
    if args.compatible_phase0_init and args.phase0_init_checkpoint is None:
        parser.error("--compatible-phase0-init requires --phase0-init-checkpoint")
    if (
        args.phase0_init_checkpoint is not None
        and not Path(args.phase0_init_checkpoint).is_file()
    ):
        parser.error("--phase0-init-checkpoint does not exist")
    checkpoint_directory = Path(
        args.checkpoint_dir
        or str(output / str(checkpoint_config.get("directory", "checkpoints")))
    )
    with RunLock(output / "run.lock", force=args.force_unlock):
        data = load_experiment_data(config)
        status = ExperimentStatus(output / "run_status.json", data.input_fingerprint)
        status.mark_running()
        ablations = list(config["ablations"])
        if args.ablation is not None:
            unknown = set(args.ablation) - set(ablations)
            if unknown:
                parser.error("unknown ablations: %s" % sorted(unknown))
            ablations = list(dict.fromkeys(args.ablation))
        if args.smoke and not args.all_smoke_variants:
            ablations = ablations[:1]
        strategy = str(config["continual"]["strategy"])
        records: list[PhaseMetrics] = []
        try:
            for seed in config["project"]["seeds"]:
                for ablation in ablations:
                    checkpoint_path = (
                        checkpoint_directory
                        / ("seed_%d__%s.pt" % (int(seed), str(ablation)))
                        if checkpoint_enabled
                        else None
                    )
                    checkpoint_text = None if checkpoint_path is None else str(checkpoint_path.resolve())
                    progress = {"phase": -1}
                    status.update_variant(int(seed), str(ablation), "running", -1, checkpoint_text)

                    def record_progress(phase_id: int) -> None:
                        progress["phase"] = int(phase_id)
                        status.update_variant(int(seed), str(ablation), "running", int(phase_id), checkpoint_text)

                    artifacts = execute_variant(
                        config,
                        data,
                        seed=int(seed),
                        method="gatedprov",
                        strategy=strategy,
                        ablation=str(ablation),
                        checkpoint_path=None if checkpoint_path is None else str(checkpoint_path),
                        resume=(args.resume and checkpoint_path is not None and checkpoint_path.is_file()),
                        progress_callback=record_progress,
                        max_continual_phases=args.max_phases,
                        phase0_init_checkpoint=args.phase0_init_checkpoint,
                        compatible_phase0_init=args.compatible_phase0_init,
                    )
                    records.extend(artifacts.records)
                    status.update_variant(int(seed), str(ablation), "completed", progress["phase"], checkpoint_text)
            persist_results(records, config, str(output), input_fingerprint=data.input_fingerprint)
            status.mark_complete()
        except BaseException as error:
            status.mark_failed(repr(error))
            raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
