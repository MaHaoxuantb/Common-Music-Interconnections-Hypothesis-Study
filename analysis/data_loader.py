import pandas as pd


def _normalize_column(name):
    if not isinstance(name, str):
        return name
    cleaned = name.strip().lower()
    cleaned = cleaned.replace(" ", "_")
    return cleaned


def load_data(path="data.csv"):
    df = pd.read_csv(path)
    df.columns = [_normalize_column(c) for c in df.columns]

    # Normalize known column names that can be ambiguous after cleanup.
    rename_map = {
        "track_id": "track_id",
        "mother_tongue": "mother_tongue",
        "joyful_activation": "joyful_activation",
    }
    df = df.rename(columns=rename_map)

    # Coerce numeric columns, keep categorical as-is.
    numeric_cols = [
        "amazement",
        "solemnity",
        "tenderness",
        "nostalgia",
        "calmness",
        "power",
        "joyful_activation",
        "tension",
        "sadness",
        "mood",
        "liked",
        "disliked",
        "age",
        "gender",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def list_columns(path="data.csv"):
    df = pd.read_csv(path)
    return list(df.columns)
