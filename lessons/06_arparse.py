import pandas as pd          
from argparse import ArgumentParser
from pathlib import Path

args = ArgumentParser(description="Transform Data for Model Build --")

current_folder = Path(__file__).resolve().parent()

def transform(file_path: Path)-> pd.DataFrame:
    """ """
    if not file_path.exists:
        raise ValueError("File Doesn't Exists")
    df = pd.read_csv(file_path)
    if df.empty:
        raise ValueError("Loaded Dataframe is Empty")
    if not isinstance(df, pd.DataFrame):
        raise ValueError("Loaded Data isn't a Dataframe")
    return df
    
def parse(argv=None):
    parse = ArgumentParser(description="Load Data")
    parse.add_argument(
        "--data_path",
        default=current_folder / "temp_data.csv" 
    )
    args = parse.parse_args(argv)
    return args
    
def main(argv=None):
    args = parse(argv)
    df = transform(args.data_path)
if __name__=="__main__":
    main()