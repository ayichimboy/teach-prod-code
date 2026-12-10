import json
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, Request
from contextlib import asynccontextmanager
from pydantic import BaseModel, ConfigDict, Field

ROOT_DIR = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT_DIR / "output_files"

class PredictionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    bill_length_mm: float = Field(gt=0, allow_inf_nan=False)


@asynccontextmanager
async def lifespan(app: FastAPI):
    metadata = json.loads(
        (ARTIFACT_DIR / "metadata.json").read_text(encoding="utf-8")
    )
    model = joblib.load(ARTIFACT_DIR / "linear_regression_model.pkl")
    feature_names = metadata["feature_names"]

    if feature_names != list(model.feature_names_in_):
        raise RuntimeError("metadata.json and the model disagree on feature names.")
    if set(feature_names) != set(PredictionInput.model_fields):
        raise RuntimeError("The API request fields do not match the model features.")
    app.state.model = model
    app.state.feature_names = feature_names
    yield


app = FastAPI(lifespan=lifespan)


@app.post("/predict")
def predict(payload: PredictionInput, request: Request) -> dict[str, float]:
    features = pd.DataFrame(
        [payload.model_dump()], columns=request.app.state.feature_names
    )
    prediction = request.app.state.model.predict(features)[0]
    return {"body_mass_g": float(prediction)}