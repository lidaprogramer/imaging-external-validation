"""Command line: extval download | run | check"""

from __future__ import annotations

import argparse

import pandas as pd

from .bootstrap import cluster_bootstrap


def main(argv=None):
    parser = argparse.ArgumentParser(prog="extval", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    get = commands.add_parser("download", help="download CAMELYON17-WILDS (about 10.7 GB)")
    get.add_argument("--data-dir", default="data/camelyon17")
    study = commands.add_parser("run", help="run a complete study from a config file")
    study.add_argument("config")
    check = commands.add_parser(
        "check", help="validate any model from a CSV with columns: patient, center, y, p"
    )
    check.add_argument("csv")
    check.add_argument("--n-boot", type=int, default=1000)
    check.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    if args.command == "download":
        from .data import download

        print(download(args.data_dir))
    elif args.command == "run":
        from .pipeline import run

        run(args.config)
    else:
        df = pd.read_csv(args.csv, dtype={"patient": str})
        missing = {"patient", "center", "y", "p"} - set(df.columns)
        if missing:
            parser.error(f"missing columns: {sorted(missing)}")
        for center, part in df.groupby("center"):
            table = cluster_bootstrap(part.y, part.p, part.patient, args.n_boot, args.seed)
            print(f"\nCenter {center}: {len(part)} rows, {part.patient.nunique()} patients")
            print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
