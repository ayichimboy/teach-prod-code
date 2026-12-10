import pandas as pd
import joblib
import json
from datetime import datetime
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

today = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
DATA_DIR = Path(__file__).resolve().parents[0]

def load_data(file_path):
    df = pd.read_csv(file_path)
    if df.empty:
        raise ValueError(f"File {file_path} is empty.")
    return df

def clean_data(df):
    df.columns = df.columns.str.lower().str.replace(" ", "_")
    selected_cols = ["bill_length_mm", "body_mass_g"]
    
    df = df.dropna(subset = selected_cols)
    for col in selected_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[df['species'].isin(['Adelie', 'Chinstrap', 'Gentoo'])]
    return df

def get_features_and_target(df):
    X = df[['bill_length_mm']]
    y = df['body_mass_g']
    return X, y

def expoter_model(model, export_path):
    joblib.dump(model, export_path)
    print(f"Model exported to {export_path}")

def main():
    print("Starting Processing, Hold-on tight 🧑🏾‍🚀🚀")
    file_path = DATA_DIR / "penguins.csv"
    if not file_path.exists():
        raise FileNotFoundError(f"File {file_path} does not exist.")    
    if not file_path.suffix in [".csv"]:
        raise ValueError(f"File {file_path} is not a valid data file.") 

    df = load_data(file_path)
    df = clean_data(df)
    X, y = get_features_and_target(df)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,        random_state=42)
  
    model = LinearRegression()
    model.fit(X_train, y_train)
  
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    final_results = pd.DataFrame([{"mse": round(mse,2),
                     "r-squared": round(r2,2),
                     "mae": round(mae, 2),
                     "mean" : y_test.mean(),
                     "min" : y_test.min(),
                     "std" : y_test.std(),
                     "count_test_data": len(X_test)
                     }])
    print(f"Mean Squared Error: {mse:2f}")
    print(f"R-squared: {r2:2f}")

    EXPORT_DIR = DATA_DIR.parent
    export_folder = EXPORT_DIR / "output_files"
    export_folder.mkdir(parents=True, exist_ok=True)
    
    metadata = {
    "feature_names": X.columns.tolist(),
    "target_name": y.name,
    "feature_units": {"bill_length_mm": "mm"},
    "target_unit": "g",
                }

    metadata_path = export_folder / "metadata.json"
    export_path = export_folder / "linear_regression_model.pkl"
    summary_path = export_folder / "results_summary.csv"
    
    final_results.to_csv(summary_path, index=False)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    expoter_model(model, export_path)
    print(f"Models Created and Deployed successfully to: {export_path}")
if __name__=="__main__":
    main()

