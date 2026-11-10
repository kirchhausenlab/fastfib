from __future__ import annotations

import argparse
import subprocess
import sys

from fastfib import __version__


def _command_module(command: str) -> str:
    return f"fastfib.commands.{command.replace('-', '_')}"


def _run_command(command: str, passthrough_args: list[str]) -> int:
    return subprocess.call([sys.executable, "-m", _command_module(command), *passthrough_args])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="fastfib",
        description="FastFIB denoising toolkit.",
    )
    parser.add_argument("--version", action="store_true", help="Print version and exit.")
    subparsers = parser.add_subparsers(dest="command")

    for name in ("train", "train-deblur", "finetune", "inference", "preprocess", "align"):
        subparser = subparsers.add_parser(name, help=f"Run {name}.py")
        subparser.add_argument("args", nargs=argparse.REMAINDER, help="Arguments passed to the script")

    args = parser.parse_args(argv)

    if args.version:
        print(f"fastfib {__version__}")
        return

    if args.command is None:
        parser.print_help()
        return

    passthrough_args = args.args
    if passthrough_args and passthrough_args[0] == "--":
        passthrough_args = passthrough_args[1:]

    raise SystemExit(_run_command(args.command, passthrough_args))


if __name__ == "__main__":
    main()
