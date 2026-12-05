from __future__ import annotations

import argparse
from pathlib import Path

from src.final_data_pipeline import run_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Block 9 lesson 12 data collection pipeline."
    )
    parser.add_argument(
        "--n-orders",
        type=int,
        default=160,
        help="number of main orders (40..3000)",
    )
    parser.add_argument(
        "--page-size",
        type=int,
        default=10,
        help="API page size",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="base directory for outputs (default: current directory)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = run_pipeline(
        n_orders=args.n_orders,
        page_size=args.page_size,
        base_dir=args.output_dir,
        verbose=True,
    )
    print("\nDone.")
    print("Output:", results["out_dir"])
    print("Quality report:", results["out_dir"] / "reports" / "quality_report.json")


if __name__ == "__main__":
    main()