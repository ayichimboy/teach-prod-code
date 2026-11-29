"""            

"""
import pandas as pd                       
from pathlib import Path                   
import logging
from logging.handlers import RotatingFileHandler
logger = logging.getLogger(__name__)

def logging_lesson():
    current_folder = Path(__file__).resolve().parent
    output_folder = current_folder / "output_files"
    output_folder.mkdir(exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        handlers=[
        RotatingFileHandler(output_folder / 'app.log', 
                            maxBytes=10000, backupCount=2),
        logging.StreamHandler()],
        format='%(asctime)s %(levelname)s %(name)s %(message)s'
         )
    logger.info("Loading Temperature data")
    try:
        df= pd.read_csv(current_folder / "temp_data.csv")
        logger.info(f"Data Loadaed Successfully: {df.shape}")
    except ValueError:
        logger.exception("Dataframe Failed to Load")       
    logger.info("Data Loading Complete...")
    
if __name__=="__main__":
    logging_lesson()



