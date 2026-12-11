from __future__ import annotations

import sys

from .cli import extract_main


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv == ["gui"]:
        from .ui.app import run_app

        run_app()
        return
    raise SystemExit(extract_main(argv=argv))


if __name__ == "__main__":
    main()
