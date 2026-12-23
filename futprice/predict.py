"""Fase 5 · Predicción: lo que consulta la interfaz."""

import json

import joblib
import numpy as np
import pandas as pd

from futprice.clean import load_cards
from futprice.config import Season, SeasonError
from futprice.train import round_price


def format_price(value: float) -> str:
    return f"{value:,.0f}".replace(",", ".")


def format_estimate(value: float) -> str:
    return format_price(round_price(value))


def band_labels(cuts: list[int]) -> list[str]:
    text = [format_price(c) for c in cuts]
    middle = [f"De {a} a {b}" for a, b in zip(text, text[1:], strict=False)]
    return [f"Menos de {text[0]}", *middle, f"{text[-1]} o más"]


def probabilities(row: pd.Series, cuts: list[int]) -> np.ndarray:
    return row[[f"p_{i}" for i in range(len(cuts) + 1)]].to_numpy(dtype=float)


def load_results(season: Season) -> tuple[pd.DataFrame, dict]:
    """Cartas con su predicción, y métricas del entrenamiento."""
    path = season.model_dir / "predictions.csv"
    if not path.exists():
        raise SeasonError(f"{season.name} no está entrenada: ejecuta sync.bat {season.id}")
    predictions = pd.read_csv(path, dtype={"CardId": str})
    metrics = json.loads((season.model_dir / "metrics.json").read_text(encoding="utf-8"))
    return load_cards(season).merge(predictions, on="CardId", validate="one_to_one"), metrics


def load_model(season: Season) -> dict:
    # joblib ejecuta código al cargar: abre solo modelos entrenados en este equipo.
    return joblib.load(season.model_dir / "model.joblib")
