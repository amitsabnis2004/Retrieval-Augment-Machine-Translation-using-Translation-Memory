"""python -m src.evaluation score|compare"""
import argparse
import json
from functools import partial
from pathlib import Path

from src.evaluation import metrics
from src.evaluation.compare import compare_files
from src.evaluation.score import score_file


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m src.evaluation")
    commands = parser.add_subparsers(dest="command", required=True)

    score = commands.add_parser("score", help="score one predictions file")
    score.add_argument("file", type=Path)
    score.add_argument("--name", required=True)
    score.add_argument("--out", type=Path, default=Path("results"))
    score.add_argument("--bertscore", action="store_true")
    score.add_argument("--device", choices=("cpu", "cuda"), default="cpu")

    compare = commands.add_parser("compare", help="compare system A with system B")
    compare.add_argument("a", type=Path)
    compare.add_argument("b", type=Path)
    compare.add_argument("--min-score", type=float, default=0.0,
                         help="matched also needs a first match with this dense_score")
    compare.add_argument("--out", type=Path, help="also write the JSON to this new file")

    args = parser.parse_args(argv)
    try:
        if args.command == "score":
            fn = partial(metrics.bertscore, device=args.device) if args.bertscore else None
            config = {"bertscore": args.bertscore, "device": args.device}
            result = score_file(args.file, args.name, args.out, fn, config)
            print(json.dumps(result, indent=2))
        else:
            if args.out and args.out.exists():
                raise FileExistsError(f"{args.out} already exists; results are never overwritten")
            text = json.dumps(compare_files(args.a, args.b, args.min_score), indent=2)
            if args.out:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(text, encoding="utf-8")
            print(text)
    except (ValueError, OSError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
