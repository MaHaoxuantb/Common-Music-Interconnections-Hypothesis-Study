import argparse

try:
    from .data_check import data_summary
    from .data_loader import load_data
    from .hypothesis_tests import run_all
except ImportError:  # pragma: no cover
    from data_check import data_summary
    from data_loader import load_data
    from hypothesis_tests import run_all


def main():
    parser = argparse.ArgumentParser(description="Run hypothesis checks.")
    parser.add_argument("--data", default="data.csv", help="Path to data.csv")
    parser.add_argument("--out", default="analysis/hypothesis_results.csv", help="Output CSV path")
    args = parser.parse_args()

    summary = data_summary(args.data)
    print("Data summary:")
    print("Rows:", summary["rows"])
    print("Columns:", summary["columns"])

    df = load_data(args.data)
    results = run_all(df)
    results.to_csv(args.out, index=False)
    print(f"Wrote results to {args.out}")
    print(results[["hypothesis", "test", "effect", "p_value", "support", "notes"]])


if __name__ == "__main__":
    main()
