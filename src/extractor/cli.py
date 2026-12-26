from __future__ import annotations

import argparse
import json

from .agent import RuleExtractor, get_extractor
from .config import Settings
from .conversation import Conversation
from .eval import evaluate, evaluate_multi_turn, write_gold
from .schemas import ExtractedProfile


def _print_profile(profile: ExtractedProfile) -> None:
    print(json.dumps(profile.model_dump(), indent=2))


def cmd_extract(args: argparse.Namespace) -> int:
    conv = Conversation(settings=Settings())
    for message in args.message:
        profile = conv.say(message)
    _print_profile(profile)
    print(f"\nusage: {json.dumps(conv.usage_total)}")
    return 0


def cmd_repl(args: argparse.Namespace) -> int:
    conv = Conversation(settings=Settings())
    print("Type a message per line. Blank line or Ctrl-D to finish.\n")
    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            break
        conv.say(line)
        print(json.dumps(conv.profile.model_dump(), indent=2))
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    settings = Settings()
    factory = (lambda: RuleExtractor()) if args.rules or not settings.api_key else (
        lambda: get_extractor(settings)
    )
    report = evaluate(factory)
    report["multi_turn"] = evaluate_multi_turn(factory)
    report["backend"] = "rules" if isinstance(factory(), RuleExtractor) else settings.model
    print(json.dumps(report, indent=2))
    if args.json_out:
        from pathlib import Path

        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {out}")
    return 0 if report["multi_turn"]["passed"] else 1


def cmd_gold(args: argparse.Namespace) -> int:
    n = write_gold(Settings().gold_path)
    print(f"wrote {n} gold cases to {Settings().gold_path}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("extractor.api:app", host=args.host, port=args.port, reload=False)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="extractor", description="Conversational requirement extraction.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_extract = sub.add_parser("extract", help="extract a profile from one or more messages")
    p_extract.add_argument("message", nargs="+")
    p_extract.set_defaults(func=cmd_extract)

    p_repl = sub.add_parser("repl", help="interactive multi-turn session")
    p_repl.set_defaults(func=cmd_repl)

    p_eval = sub.add_parser("eval", help="score against the labelled gold set")
    p_eval.add_argument("--rules", action="store_true", help="force the offline rule baseline")
    p_eval.add_argument("--json-out", default=None)
    p_eval.set_defaults(func=cmd_eval)

    p_gold = sub.add_parser("gold", help="write the gold set to data/gold.jsonl")
    p_gold.set_defaults(func=cmd_gold)

    p_serve = sub.add_parser("serve", help="run the HTTP API")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8001)
    p_serve.set_defaults(func=cmd_serve)

    args = parser.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
