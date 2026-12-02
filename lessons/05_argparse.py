import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

CURRENT_DIR = Path(__file__).resolve().parent
FEATURES = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
TARGET = "species"


def load_clean_data(file_path: Path) -> pd.DataFrame:
    """Load and clean the columns needed for species classification."""
    df = pd.read_csv(file_path)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    required = [TARGET, *FEATURES]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    df = df.loc[:, required].copy()
    df[FEATURES] = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    df = df.dropna()
    if df.empty:
        raise ValueError("No usable penguin rows after cleaning.")
    return df


def split_data(df: pd.DataFrame, test_size: float, random_state: int):
    """Create a reproducible split that preserves species proportions."""
    X = df[FEATURES]
    y = df[TARGET]
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )


def train_model(X_train, y_train, n_estimators: int, random_state: int):
    """Train an XGBoost classifier on the encoded species labels."""
    model = XGBClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
    )
    model.fit(X_train, y_train)
    return model


def model_report(model, X_test, y_test, encoder: LabelEncoder) -> str:
    """Report precision, recall, and F1 using the original species names."""
    predictions = encoder.inverse_transform(model.predict(X_test).astype(int))
    return classification_report(y_test, predictions, zero_division=0)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate a penguin species classifier."
    )
    parser.add_argument(
        "--data-path", type=Path, default=CURRENT_DIR / "penguins.csv",
        help="Path to the input CSV. Defaults to penguins.csv beside this script.",
    )
    parser.add_argument(
        "--n-estimators", type=int, default=1000,
        help="Number of boosting trees. Default: 1000.",
    )
    parser.add_argument(
        "--test-size", type=float, default=0.2,
        help="Fraction of rows reserved for testing. Default: 0.2.",
    )
    parser.add_argument(
        "--random-state", type=int, default=42,
        help="Seed used for splitting and training. Default: 42.",
    )
    args = parser.parse_args(argv)
    if args.n_estimators < 1:
        parser.error("--n-estimators must be at least 1.")
    if not 0 < args.test_size < 1:
        parser.error("--test-size must be between 0 and 1.")
    if not 0 <= args.random_state <= 2**32 - 1:
        parser.error("--random-state must be between 0 and 4294967295.")
    return args


def model_dev_valid(argv=None) -> None:
    args = parse_args(argv)
    df = load_clean_data(args.data_path)
    X_train, X_test, y_train, y_test = split_data(
        df, test_size=args.test_size, random_state=args.random_state
    )

    encoder = LabelEncoder()
    y_train_encoded = encoder.fit_transform(y_train)
    model = train_model(
        X_train, y_train_encoded,
        n_estimators=args.n_estimators,
        random_state=args.random_state,
    )

    print(f"Training rows: {len(X_train)} | Test rows: {len(X_test)}")
    print(model_report(model, X_test, y_test, encoder))


if __name__ == "__main__":
    model_dev_valid()
