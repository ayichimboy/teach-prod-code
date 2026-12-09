from pathlib import Path 
import pandas as pd             


current_folder = Path(__file__).resolve().parent
global_folder = Path(__file__).resolve().parent.parent
current_working_dir = Path('.')
folder_path = Path(__file__)
file_folder = Path(__file__).parent
data_folder = file_folder / "penguins.csv"

print(f"current folder path: {current_folder}")
print(f"Global folder path: {global_folder}")
print(f"Current Working Directory: {current_working_dir}")
print(f"file folder: {file_folder}")
print(f"Folder Path: {folder_path}")


df = pd.read_csv(data_folder)
df.columns = df.columns.str.lower().str.replace(" ", "_")
print(df.columns)