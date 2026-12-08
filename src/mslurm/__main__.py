# PYTHON_ARGCOMPLETE_OK
"""Entry point: `mslurm COMMAND ...`."""

from __future__ import annotations

import argparse
import os
import sys

from mslurm import MslurmError, __version__, complete
from mslurm.cli import cancel, clean, dispatch, info, init, launch, logs, pull, queue, shell, show, starts, submit, wandb_link, watch

COMMANDS = (submit, launch, dispatch, queue, starts, logs, watch, wandb_link, show, cancel, pull, info, clean, shell, init)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mslurm",
        description="Submit to and inspect several Slurm clusters over SSH.",
        epilog="Anything after `--` is passed through: the job command for `mslurm submit`, a remote command for `mslurm ssh`.",
    )
    parser.add_argument("--version", action="version", version=f"mslurm {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)
    for module in COMMANDS:
        module.add_parser(sub)
    complete.attach(parser)
    return parser


def _autocomplete(parser: argparse.ArgumentParser, command: str | None) -> None:
    """Answer a shell's TAB request (`_ARGCOMPLETE` set) and exit; a shortcut like `mq` completes `mslurm mq`."""
    if "_ARGCOMPLETE" not in os.environ:
        return
    import argcomplete

    if command:
        parser = next(a for a in parser._actions if a.dest == "command").choices[command]
    argcomplete.autocomplete(parser, always_complete_options=False)


def main(argv: list[str] | None = None, command: str | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    rest: list[str] = []
    if "--" in argv:
        cut = argv.index("--")
        argv, rest = argv[:cut], argv[cut + 1 :]
    parser = build_parser()
    _autocomplete(parser, command)
    args = parser.parse_args(argv)
    args.rest = rest
    try:
        return int(args.run(args) or 0)
    except MslurmError as exc:
        print(f"mslurm: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    except BrokenPipeError:
        return 0


def _shortcut(command: str):
    """`mq`, `ms`, `mf`, `ml`, `mc`, `mwb` on PATH: the same as `mslurm mq ...` etc."""
    return lambda: main([command, *sys.argv[1:]], command)


mq, ms, mf, ml, mc, mwb = _shortcut("mq"), _shortcut("ms"), _shortcut("mf"), _shortcut("ml"), _shortcut("mc"), _shortcut("mwb")


if __name__ == "__main__":
    sys.exit(main())
