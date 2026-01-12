import pandas as pd

EMOTION_COLS = [
    "amazement",
    "solemnity",
    "tenderness",
    "nostalgia",
    "calmness",
    "power",
    "joyful_activation",
    "tension",
    "sadness",
]

PREFERENCE_COLS = ["liked", "disliked", "mood"]
DEMOGRAPHIC_COLS = ["age", "gender", "mother tongue", "genre", "track id"]


def _strip_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [col.strip() if isinstance(col, str) else col for col in df.columns]
    return df


def _strip_string_values(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].astype(str).str.strip()
        df[col] = df[col].replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
    return df


def _coerce_numeric(df: pd.DataFrame, columns) -> pd.DataFrame:
    df = df.copy()
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = _strip_columns(df)
    df = _strip_string_values(df)
    numeric_cols = EMOTION_COLS + PREFERENCE_COLS + ["age", "gender"]
    df = _coerce_numeric(df, numeric_cols)
    return df


def available_columns(df: pd.DataFrame) -> set:
    return set(df.columns)
