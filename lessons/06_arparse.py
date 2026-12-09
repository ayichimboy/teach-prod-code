import pandas as pd
from argparse import ArgumentParser
from pathlib import Path


CURRENT_FOLDER = Path(__file__).resolve().parent


def transform(file_path: Path) -> pd.DataFrame:
    """Load and validate a CSV file."""

    if not file_path.is_file():
        raise FileNotFoundError(f"File does not exist: {file_path}")

    df = pd.read_csv(file_path)

    if df.empty:
        raise ValueError("Loaded DataFrame is empty")

    return df


def parse(argv=None):
    """Parse command-line arguments."""

    parser = ArgumentParser(description="Load and transform data")

    parser.add_argument(
        "--data-path",
        type=Path,
        default=CURRENT_FOLDER / "temp_data.csv",
        help="Path to the input CSV file"
    )

    return parser.parse_args(argv)


def main(argv=None):
    """Execute the data processing pipeline."""

    args = parse(argv)

    df = transform(args.data_path)

    print(f"Successfully loaded {len(df)} rows")
    print(df.head())


if __name__ == "__main__":
    main()