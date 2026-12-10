from pathlib import Path
import pandas as pd
import numpy as np
import requests


DATA_DIR = Path(__file__).resolve().parents[0]
file_path = DATA_DIR / "penguins.csv"

if not file_path.exists():
    raise FileNotFoundError(f"File {file_path} does not exist.")
if not file_path.suffix.isin([".csv", "xlsx"]):
    raise ValueError(f"File {file_path} is not a valid data file.")

df = pd.read_csv(file_path)
if df.empty:
    raise ValueError(f"File {file_path} is empty.")
