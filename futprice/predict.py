"""Fase 5 · Predicción: lo que consulta la interfaz."""

import json

import joblib
import pandas as pd

from futprice.clean import load_cards
from futprice.config import Season, SeasonError
from futprice.features import build_features
from futprice.train import PROBS, predict_position


def format_price(value: float) -> str:
    return f"{value:,.0f}".replace(",", ".")


def band_labels(cuts: list[int]) -> list[str]:
    low, high = map(format_price, cuts)
    return [f"Menos de {low}", f"De {low} a {high}", f"{high} o más"]


def load_results(season: Season) -> tuple[pd.DataFrame, dict]:
    """Cartas con sus probabilidades (vacías si su posición no se pudo entrenar) y métricas."""
    path = season.model_dir / "predictions.csv"
    if not path.exists():
        raise SeasonError(f"{season.name} no está entrenada: ejecuta sync.bat {season.id}")
    predictions = pd.read_csv(path, dtype={"CardId": str})
    metrics = json.loads((season.model_dir / "metrics.json").read_text(encoding="utf-8"))
    return load_cards(season).merge(predictions, on="CardId", how="left"), metrics


def load_model(season: Season) -> dict:
    # joblib ejecuta código al cargar: abre solo modelos entrenados en este equipo.
    return joblib.load(season.model_dir / "model.joblib")


def predict_card(card: pd.DataFrame, bundle: dict, season: Season) -> pd.DataFrame:
    """Probabilidades de una carta (tabla de una fila), por posición."""
    x = build_features(card, season)
    rows = {p: predict_position(bundle["models"][p], x)[0] for p in card["Pos"].iloc[0] if p in bundle["models"]}
    return pd.DataFrame.from_dict(rows, orient="index", columns=PROBS)
