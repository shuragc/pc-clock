"""Command-line interface for PC-Clock scoring of bulk RNA-seq, microarray, or scRNA-seq matrices."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd

from .model import PCClockModel, PCClockParams

DEFAULT_PARAMS = Path(__file__).resolve().parents[1] / "results" / "pcclock_params_v1.json"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="pcclock",
        description="Score plasma cell / myeloma expression matrices with the frozen orthogonal PC-Clock model.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_sc = sub.add_parser("score", help="Score a genes x samples/cells TSV/CSV expression matrix")
    p_sc.add_argument("--input", "-i", required=True, type=Path, help="Input expression matrix (genes in first col)")
    p_sc.add_argument("--output", "-o", required=True, type=Path, help="Output CSV path for PC-Clock scores")
    p_sc.add_argument("--params", "-p", default=DEFAULT_PARAMS, type=Path, help="Locked PC-Clock JSON parameter file")
    p_sc.add_argument("--sep", default=None, help="Delimiter (auto-detected from .tsv/.csv if omitted)")
    p_sc.add_argument("--no-benchmarks", action="store_true", help="Skip benchmark signatures")
    args = parser.parse_args(argv)

    if args.cmd == "score":
        sep = args.sep or ("\t" if str(args.input).lower().endswith((".tsv", ".tsv.gz", ".txt", ".txt.gz")) else ",")
        expr = pd.read_csv(args.input, sep=sep, index_col=0)
        params = PCClockParams.load(args.params)
        model = PCClockModel(params)
        scores = model.score(expr, include_benchmarks=not args.no_benchmarks)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        scores.to_csv(args.output)
        print(f"Scored {scores.shape[0]} samples/cells -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
