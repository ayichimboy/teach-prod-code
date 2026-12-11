import pandas as pd
import seaborn as sns
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt


def load_data(file_path: Path) -> Path:
    if not file_path.exists():
        raise ValueError("File Path Doesn't Eists")
    df = pd.read_csv(file_path)
    return df


def clean_data(df: pd.DataFrame, selected_col: list = ["species", "sex"]):
    dfx = df.copy()
    dfx.columns = dfx.columns.str.lower().str.strip().str.replace(" ", "_")
    if dfx.empty:
        raise ValueError("File is Empty")
    dfx = dfx.dropna(subset=selected_col)
    return dfx


def create_pca(df, scaler=None, ncomp=2):
    """Create PCA dataset"""
    dfx = df.copy()
    X = df.select_dtypes(include=["number", "float"])
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    if scaler is not None:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    pca = PCA(n_components=ncomp)
    x_pca = pca.fit_transform(X_scaled)
    p_cols = list(range(1, ncomp + 1))
    df_pca = pd.DataFrame(x_pca, columns=[f"PC{x}" for x in p_cols])
    df_pca["species"] = df["species"].values

    return df_pca


def pca_plot(df_pca, hue="species"):
    """PCA Plot"""
    fig, axes = plt.subplots(figsize=(12, 8))
    sns.scatterplot(x="PC1", y="PC2", data=df_pca, s=70, hue=hue, ax=axes)
    axes.set_xlabel("Principal Component 1", fontsize=10)
    axes.set_ylabel("Principal Component 2", fontsize=10)
    axes.set_title("Penguin PCA", fontsize=14)
    fig.tight_layout()
    return fig
