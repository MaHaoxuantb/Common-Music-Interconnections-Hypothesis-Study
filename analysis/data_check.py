try:
    from .data_loader import load_data
except ImportError:  # pragma: no cover
    from data_loader import load_data


def data_summary(path="data.csv"):
    df = load_data(path)
    summary = {
        "rows": len(df),
        "columns": list(df.columns),
        "missing_by_column": df.isna().sum().to_dict(),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
    }
    return summary


if __name__ == "__main__":
    summary = data_summary()
    print("Rows:", summary["rows"])
    print("Columns:", summary["columns"])
    print("Missing by column:", summary["missing_by_column"])
    print("Dtypes:", summary["dtypes"])
