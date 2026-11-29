"""           
Portable paths, creating directories and discovering files.

Path objects support / for joining; resolve makes an absolute path. mkdir creates the folder, not the file. Avoid relying on the current working directory.

"""
import pandas as pd                  
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def path_lesson():
    FILE_PATH = ROOT / "temp_data.csv"

    
    if not FILE_PATH.exists():
        raise FileExistsError("File Doesen't Exist")
    df = pd.read_csv(FILE_PATH)
    if df.empty:
        raise ValueError("Loaded File is Empty")

    summary = df.describe()
    export_folder = ROOT / "output_files"
    export_folder.mkdir(parents=True, exist_ok=True)
    summary.to_csv("descriptive_statistics.csv", index=False)
    export_path = export_folder / "descriptive_statistics.csv"
    
    summary.to_csv(export_path, index_label="statistics")
    print(f"Data Loading and Validation Complete ...\n"
          f"Number of columns: {df.shape[1]}\n"
          f"Number of Rows: {df.shape[0]}")
    print([path.name for path in export_folder.glob("*.csv")])
    print("Analysis Completed ... ✅✅✅")
    
if __name__=="__main__":
    path_lesson()