"""Look up fits by plaintext query, printing one JSON line per match.

Usage:
    python -m benchmarks.real_world.fitsdb DB "ozone 34.05,-118.24 2024-03"
    python -m benchmarks.real_world.fitsdb DB "TMAX station:USW00023174 2020-01..2024-12" --limit 12
    python -m benchmarks.real_world.fitsdb DB --info
"""

import argparse
import json
import sys

from . import query as queries
from . import schema


def main(argv: list[str] | None = None) -> int:
    """Run the CLI; see the module docstring."""
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks.real_world.fitsdb",
        description=__doc__.split("\n")[0],
    )
    parser.add_argument(
        "db", help="the database's directory, such as /fits/epa.rocksdb"
    )
    parser.add_argument(
        "query",
        nargs="?",
        help="'<variable> <lat>,<lon> [time]' or '<variable> station:<id> [time]'",
    )
    parser.add_argument("--limit", type=int, help="print at most this many fits")
    parser.add_argument(
        "--info",
        action="store_true",
        help="print the database's variables and months instead",
    )
    args = parser.parse_args(argv)
    db = queries.open_fits(args.db)
    try:
        meta = schema.read_meta(db)
        if args.info or not args.query:
            first, last = (
                queries.month_text(0, meta["first_year"]),
                queries.month_text(meta["n_months"] - 1, meta["first_year"]),
            )
            print(
                json.dumps(
                    {
                        "dataset": meta.get("dataset"),
                        "months": f"{first}..{last}",
                        "variables": {
                            spec["name"]: {k: v for k, v in spec.items() if k != "name"}
                            for spec in meta["variables"].values()
                        },
                        "term_counts": meta["layout"]["term_counts"],
                    },
                    indent=1,
                )
            )
            return 0
        try:
            parsed = queries.parse(meta, args.query)
        except ValueError as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        print(
            f"# {parsed.variable} at location {parsed.location} ({parsed.latitude:.4f},{parsed.longitude:.4f}), "
            f"{parsed.distance_km:.1f} km from the query",
            file=sys.stderr,
        )
        for key, record in queries.scan(db, meta, parsed, args.limit):
            print(json.dumps({"key": queries.describe(meta, key), **record}))
        return 0
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
