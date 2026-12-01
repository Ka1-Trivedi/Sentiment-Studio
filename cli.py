from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from sentiment_engine import NPZ_WEIGHTS_PATH, VOCAB_PATH, NumpySentimentEngine


def _log_line(message: str) -> None:
    timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    print(f"[{timestamp}] {message}", flush=True)


def _run_prediction(
    engine: NumpySentimentEngine,
    text: str,
    quiet: bool,
    as_json: bool,
) -> None:
    log_fn = None if (quiet or as_json) else _log_line
    result = engine.predict(text, log=log_fn)

    if as_json:
        print(json.dumps(result), flush=True)
    elif quiet:
        print(f"{result['label']} ({result['confidence']}% | score={result['score']:.6f})", flush=True)
    else:
        print("-" * 72, flush=True)
        print(
            f"Prediction: {result['label']} | Confidence: {result['confidence']}% | "
            f"Score: {result['score']:.6f}",
            flush=True,
        )
        print("-" * 72, flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="sentiment-cli",
        description="Sentiment Studio CLI model runner with inner working logs.",
    )
    parser.add_argument(
        "text",
        nargs="*",
        help="Input text to analyze. Omit for interactive mode or piped stdin.",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress inner working logs and print only the final prediction.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Output JSON only (suppresses inner working logs).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="Optional directory containing model_weights.npz and vocab.json.",
    )
    args = parser.parse_args()

    weights_path = (args.models_dir / "model_weights.npz") if args.models_dir else NPZ_WEIGHTS_PATH
    vocab_path = (args.models_dir / "vocab.json") if args.models_dir else VOCAB_PATH

    engine = NumpySentimentEngine(weights_path=weights_path, vocab_path=vocab_path)
    startup_log = None if (args.quiet or args.as_json) else _log_line
    engine.load(log=startup_log)

    if args.text:
        joined = " ".join(args.text).strip()
        if not joined:
            print("Error: input text cannot be empty.", file=sys.stderr)
            return 1
        _run_prediction(engine, joined, args.quiet, args.as_json)
        return 0

    if not sys.stdin.isatty():
        processed = 0
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            _run_prediction(engine, line, args.quiet, args.as_json)
            processed += 1
        if processed == 0:
            print("Error: no non-empty input lines provided on stdin.", file=sys.stderr)
            return 1
        return 0

    print("Interactive Sentiment Studio CLI (type 'exit' or 'quit' to stop)", flush=True)
    while True:
        try:
            user_text = input("\nText> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.", flush=True)
            break
        if not user_text:
            continue
        if user_text.lower() in {"exit", "quit"}:
            print("Exiting.", flush=True)
            break
        _run_prediction(engine, user_text, args.quiet, args.as_json)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
