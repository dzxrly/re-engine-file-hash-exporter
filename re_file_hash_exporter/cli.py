from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .core.workflow import ExportWorkflow


def extract_main(argv: list[str]) -> int:
    explicit = argv[:1] == ["extract"]
    parser = argparse.ArgumentParser(
        prog="python main.py extract" if explicit else "python main.py",
        usage=(
            "%(prog)s <file.exe> [-o config.toml] [--merge-config old.toml]"
            if explicit
            else (
                "python main.py [gui]\n"
                "       python main.py <file.exe> [-o config.toml] [--merge-config old.toml]\n"
                "       python main.py extract <file.exe> [-o config.toml] [--merge-config old.toml]"
            )
        ),
        description=(
            "Export registered RE Engine resource versions."
            if explicit
            else "Run without arguments or with gui to open the desktop window. Supply an executable to export from the command line."
        ),
        allow_abbrev=False,
    )
    parser.add_argument(
        "exe_path",
        nargs="?",
        metavar="file.exe",
        type=Path,
        help="Path to an existing game executable (.exe).",
    )
    parser.add_argument(
        "-o",
        "--output",
        metavar="config.toml",
        type=Path,
        default=Path("config.toml"),
        help="Output config (default: ./config.toml).",
    )
    parser.add_argument(
        "--merge-config",
        metavar="old.toml",
        type=Path,
        help="Include historical versions from this config.",
    )
    arguments = argv[1:] if explicit else argv
    args = parser.parse_args(args=arguments)
    if args.exe_path is None:
        parser.error(message="the following argument is required: file.exe")
    if "--" not in arguments and str(object=args.exe_path).startswith("-"):
        parser.error(message=f"unrecognized argument: {args.exe_path}")
    try:
        ExportWorkflow.run_binary_export(
            source_path=args.exe_path,
            output_path=args.output,
            merge_config_path=args.merge_config,
            progress=print,
        )
    except (OSError, ValueError) as error:
        print(
            f"Extraction failed: {error}",
            file=sys.stderr,
        )
        return 1
    return 0
