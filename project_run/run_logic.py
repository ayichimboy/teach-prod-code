import pandas as pd
from datetime import datetime
import matplotlib.pyplot as plt
from myproject.business_logic import *
from sklearn.preprocessing import StandardScaler

today = datetime.now().strftime("%Y%m%d-%H%M%S")


def main():
    ROOT_DIR = Path(__file__).resolve().parents[1]
    DATA_DIR = ROOT_DIR / "data_src"
    file_path = DATA_DIR / "antatic_birds.csv"

    print("Starting Analysis ... ✅✅✅")

    df = load_data(file_path)
    df_clean = clean_data(df, selected_col=["species", "sex", "island"])
    df_pca = create_pca(df_clean, scaler=StandardScaler(), ncomp=2)

    export_dir = ROOT_DIR / "output_files"
    export_dir.mkdir(parents=True, exist_ok=True)
    fig = pca_plot(df_pca, hue="species")
    fig.savefig(export_dir / f"penguin_pca_{today}.png", dpi=300, bbox_inches="tight")
    print("Analysis Completed Successfully ... ✅✅✅")


if __name__ == "__main__":
    main()
