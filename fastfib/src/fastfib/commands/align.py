"""Command-line entry point for full-dataset alignment of one detector's stack or two paired ones."""

import argparse
import json
import signal
import sys
import threading
from pathlib import Path

from fastfib.alignment.intensity import DEFAULT_QUANTILES
from fastfib.alignment.runner import AlignmentCancelled, align_dataset
from fastfib.progress import ProgressReporter

# Shares of the wall time by step, in run order, used only to report the completed fraction.
# Mean of a 1 nm and a 5 nm run on a multi-GPU host. The proposals run beside the fit (and
# report no progress) when there are spare cores, otherwise after the corrections.
STEP_WEIGHTS = {
    "fit": 56,
    "correct": 6.5,
    "proposals": 2,
    "proposals2": 1.5,
    "outer": 0.5,
    "rigid": 5.5,
    "far": 3,
    "vote": 5,
    "render": 4,
    "band": 11,
    "export": 6,
    "depths": 1,
    "even": 3,
}

ROLES = ("primary", "secondary")


def _setting(text):
    """NAME=VALUE of a method constant; a comma-separated VALUE is a list of integers."""
    name, sep, value = text.partition("=")
    name, value = name.strip(), value.strip()
    if not sep or not name:
        raise argparse.ArgumentTypeError(f"expected NAME=VALUE, got {text!r}")
    try:
        if "," in value or name in ("separations", "band_passes"):
            parsed = [int(v) for v in value.split(",") if v.strip()]
        elif value.lstrip("-").isdigit():
            parsed = int(value)
        else:
            parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid value for {name}: {value!r}") from exc
    return name, parsed


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Align one detector's TIFF stack, or two paired ones, with shared rigid and source-row "
        "displacements. Requires a CUDA GPU."
    )
    parser.add_argument("--primary", required=True, help="Primary detector TIFF directory")
    parser.add_argument(
        "--secondary",
        help="Optional second detector TIFF directory with as many TIFFs, paired with the primary's by file order",
    )
    parser.add_argument(
        "--align-with",
        choices=("both", *ROLES),
        help="Detectors the method works on (default: every input detector); one takes both roles",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="New run directory (record, checkpoints, logs), separate from the inputs",
    )
    parser.add_argument(
        "--write",
        help="Comma-separated detectors to write: primary, secondary (default: every input detector)",
    )
    parser.add_argument(
        "--output-primary",
        help="Directory of the written primary stack (default: in the run directory, named as its input)",
    )
    parser.add_argument(
        "--output-secondary",
        help="Directory of the written secondary stack (default: in the run directory, named as its input)",
    )
    parser.add_argument(
        "--xy-nm",
        required=True,
        type=float,
        help="Stored (square) XY pixel size in nm, after any resizing. The method was validated at 1 and 5",
    )
    parser.add_argument(
        "--z-nm",
        type=float,
        help="Z step: nominal thickness of one milling step in nm, for the depth step and the even spacing;"
        " default: the XY pixel size",
    )
    parser.add_argument(
        "--fine-fit",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Refine accepted deformations row by row (default: on for XY pixels of at most 2 nm)",
    )
    parser.add_argument(
        "--no-even",
        action="store_true",
        help="Keep the aligned stack at the original slice positions; no depth estimate. By default only the"
        " stack resampled to evenly spaced depths is kept, with the estimated depths in depths.json",
    )
    parser.add_argument(
        "--keep-unspaced",
        action="store_true",
        help="With even spacing, also keep each written stack at the original slice positions, next to it as"
        " <written directory>_unspaced",
    )
    parser.add_argument(
        "--compression",
        action="store_true",
        help="Compress the TIFFs losslessly (deflate): the same pixels in smaller files; by default they are"
        " written uncompressed",
    )
    parser.add_argument(
        "--bits",
        type=int,
        choices=(8, 16),
        default=None,
        help="Saved bit depth (default: the input's). 8-bit input saved as 16-bit is stored x257; "
        "16-bit input saved as 8-bit is stretched with its intensity window",
    )
    parser.add_argument(
        "--window-quantiles",
        type=float,
        nargs=2,
        metavar=("LOWER", "UPPER"),
        default=None,
        help="16-bit input: quantiles of each detector's valid pixels stretched to 0-254 for measuring "
        "(and for 8-bit output); default 0.0001 0.9999",
    )
    parser.add_argument(
        "--workers",
        type=int,
        help="Concurrent processes; default up to 12 per CUDA device, subject to core, memory and GPU memory limits",
    )
    existing = parser.add_mutually_exclusive_group()
    existing.add_argument(
        "--resume",
        action="store_true",
        help="Reuse verified checkpoints from an identical run",
    )
    existing.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing run and output directories written by an alignment run",
    )
    parser.add_argument(
        "--no-report",
        action="store_true",
        help="Do not print the completion report (it is in the output's status.json); print one summary line",
    )
    parser.add_argument(
        "--rigid-only",
        action="store_true",
        help="Disable deformation correction",
    )
    parser.add_argument(
        "--no-multi-separation",
        action="store_true",
        help="Do not solve the positions from matches at several separations; add up the adjacent shifts",
    )
    parser.add_argument(
        "--no-band-correction",
        action="store_true",
        help="Do not correct what a slice does differently from both its sides, band by band",
    )
    parser.add_argument(
        "--remove-lean",
        action="store_true",
        help="Subtract the slow drift of the slice positions (local straight line over about 300 slices);"
        " off by default, since whether that drift is sample motion depends on the sample",
    )
    parser.add_argument(
        "--keep-clipped",
        action="store_true",
        help="Let the rigid proposals use clipped pixels (<=1 or >=254); by default they are treated"
        " like padding, together with every pixel within 12 px. For detectors with many scattered"
        " clipped pixels (ESB); off by default",
    )
    parser.add_argument(
        "--allow-unresolved-rigid",
        action="store_true",
        help="Explicitly retain zero movement for unresolved pairs and report warnings",
    )
    parser.add_argument(
        "--setting",
        action="append",
        type=_setting,
        default=[],
        metavar="NAME=VALUE",
        help="Override a method constant (see fastfib.alignment.settings.CONSTANTS); repeatable",
    )
    args = parser.parse_args(argv)
    detectors = [args.primary] + ([args.secondary] if args.secondary else [])
    available = ROLES[: len(detectors)]
    if args.align_with in (None, "both"):
        if args.align_with == "both" and len(detectors) < 2:
            parser.error("--align-with both needs --secondary")
        align_with = list(range(len(detectors)))
    elif args.align_with not in available:
        parser.error(f"--align-with {args.align_with} needs that detector")
    else:
        align_with = [available.index(args.align_with)]
    write = [w.strip() for w in args.write.split(",")] if args.write else list(available)
    if not write or any(w not in available for w in write):
        parser.error(f"--write must list detectors among {', '.join(available)}")
    if args.keep_unspaced and args.no_even:
        parser.error("--keep-unspaced needs even spacing")
    outputs = {}
    for k, role in enumerate(available):
        if role in write:
            given = getattr(args, f"output_{role}")
            outputs[k] = Path(given) if given else Path(args.output) / Path(detectors[k]).name
    if len({p.name for p in outputs.values()}) < len(outputs) and not (args.output_primary or args.output_secondary):
        outputs = {k: Path(args.output) / ROLES[k] for k in outputs}
    unspaced = {k: p.with_name(p.name + "_unspaced") for k, p in outputs.items()} if args.keep_unspaced else None
    cancelled = threading.Event()
    previous = {sig: signal.signal(sig, lambda *_: cancelled.set()) for sig in (signal.SIGINT, signal.SIGTERM)}
    progress = ProgressReporter(weights=STEP_WEIGHTS)

    try:
        report = align_dataset(
            detectors,
            args.output,
            xy_nm=args.xy_nm,
            align_with=align_with,
            outputs=outputs,
            unspaced_outputs=unspaced,
            workers=args.workers,
            resume=args.resume,
            overwrite=args.overwrite,
            deformations=not args.rigid_only,
            fine_fit=args.fine_fit,
            multi_separation=not args.no_multi_separation,
            band_correction=not args.no_band_correction,
            remove_lean=args.remove_lean,
            keep_clipped=args.keep_clipped,
            allow_unresolved_rigid=args.allow_unresolved_rigid,
            z_nm=None if args.no_even else (args.xy_nm if args.z_nm is None else args.z_nm),
            compress=args.compression,
            bits=args.bits,
            window_quantiles=tuple(args.window_quantiles) if args.window_quantiles else DEFAULT_QUANTILES,
            constants=dict(args.setting),
            cancel=cancelled.is_set,
            progress=progress,
        )
        if args.no_report:
            print(
                f"done: {report['slices']} slices, {report['applied_deformations']} deformations corrected,"
                f" {report['status'].replace('_', ' ')}",
                file=sys.stderr,
                flush=True,
            )
        else:
            print(json.dumps(report, indent=2))
    except AlignmentCancelled as exc:
        print(str(exc), file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Alignment failed: {exc}", file=sys.stderr)
        return 1
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
