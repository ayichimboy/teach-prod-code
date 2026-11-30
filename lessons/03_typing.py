"""   
The "name: str" annotation says that the "name" argument should be a string
The "-> str" annotation says that "greeting" will return a string

def greeting(name: str) -> str:
    return 'Hello ' + name
    
"""
from pathlib import Path
import pandas as pd                                       

current_folder = Path(__file__).resolve().parent

def load_data(file_path: Path) -> pd.DataFrame:
    return pd.read_csv(file_path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna()
    return df
  
    
def select_species(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    species= "Gentoo"
    df_selected = df[df["species"].eq(species)]
    return df_selected
    

def typing_lesson():
    file_path = current_folder / "penguins.csv"
    df = load_data(file_path=file_path)
    df_clean = clean_data(df=df)
    df_species = select_species(df_clean)
    print(f"Gentoo Species Data Structure: {df_species.shape}")
    print(f"Column Names Are: {df_species.columns.to_list()}")
if __name__=="__main__":
    typing_lesson()