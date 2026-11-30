from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo
from pathlib import Path   
import pandas as pd   
import logging 
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO,
        format='%(asctime)s %(levelname)s %(name)s %(message)s'
         )

current_folder = Path(__file__).resolve().parent

def handle_data(file_path: Path)-> pd.DataFrame:
    """  """
    df = pd.read_csv(file_path)
    df = df.dropna()
    gender = "FEMALE"
    female_species = df[df["sex"].eq(gender)]
    return female_species
    
    
def datetime_lesson():
    logger.info("Loading Data Step Begun .....")
    
    dated_ouput_dir = current_folder / "dated_output_folder"
    dated_ouput_dir.mkdir(parents=True, exist_ok=True)
    today = datetime.now().strftime("%Y-%m-%d") 
    file_name = f"female_species_{today}.csv"
    
    df_fem = handle_data(current_folder / "penguins.csv")
    logger.info("File loaded Successfully ....")
    saved_fem_file = dated_ouput_dir / file_name
    df_fem.to_csv(saved_fem_file, index=False)
    logger.info("File Saved Successfully ....")
    logger.info("Process Completed ...")
if __name__=="__main__":
    datetime_lesson()    