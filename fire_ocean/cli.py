"""Command-line entry points for Fire Ocean and HARU.

Installed as ``fire-ocean`` and ``haru`` console scripts (see
pyproject.toml). Zero learned parameters: every command runs the
deterministic rule/gate stack locally, no network required except
where explicitly requested.
"""

from __future__ import annotations

import argparse
import sys

from . import __version__


def _haru_chat() -> int:
    from .haru_conversation import HaruConversation

    conv = HaruConversation()
    print("HARU (zero learned parameters). 空行か Ctrl-D で終了。")
    print("例: 田中さんは医師だ。 / 明日は雨だとの噂だ。 / 田中さんは医師ですか。")
    for line in sys.stdin:
        text = line.strip()
        if not text:
            break
        reply = conv.say(text)
        print(f"HARU: {reply.reply}")
    return 0


def _zero_weight() -> int:
    from pathlib import Path

    from .haru_zero_weight import audit_package

    report = audit_package(Path(__file__).parent)
    print(f"modules audited: {report.modules_scanned}")
    print(f"learned parameters: {report.learned_parameters}")
    print(f"zero-weight ok: {report.ok}")
    return 0 if report.ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fire-ocean")
    parser.add_argument("--version", action="version",
                        version=f"fire-ocean {__version__}")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("haru-chat", help="interactive HARU conversation")
    sub.add_parser("zero-weight", help="run the zero-weight audit")
    args = parser.parse_args(argv)
    if args.command == "haru-chat":
        return _haru_chat()
    if args.command == "zero-weight":
        return _zero_weight()
    parser.print_help()
    return 0


def haru_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="haru")
    parser.add_argument("--version", action="version",
                        version=f"haru (fire-ocean {__version__})")
    parser.add_argument("command", nargs="?", default="chat",
                        choices=["chat", "zero-weight"])
    args = parser.parse_args(argv)
    if args.command == "zero-weight":
        return _zero_weight()
    return _haru_chat()


if __name__ == "__main__":
    raise SystemExit(main())
