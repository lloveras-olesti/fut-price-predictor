"""Fase 4 · Entrenamiento: por cada posición, dos clasificadores encadenados, como en el TFM.

  etapa 1: ¿la carta supera el primer corte de precio?
  etapa 2: entre las que lo superan, ¿supera también el segundo?

De las dos salen tres probabilidades (bajo, medio, alto). La evaluación usa validación cruzada agrupada por
jugador: ninguna carta de un jugador se evalúa con un modelo que haya visto otra carta suya.
"""

import json
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from futprice.config import POSITIONS, Season, SeasonError, text_key
from futprice.features import build_features, make_preprocessor

SEED = 123
FOLDS = 5
MIN_CLASS = 10  # con menos ejemplos de una clase, la etapa devuelve solo la proporción observada
BANDS = ["low", "mid", "high"]
PROBS = [f"p_{b}" for b in BANDS]

# Las clases se equilibran porque las cartas caras son pocas (7 % en FC 24) y son las que más interesa detectar.
FOREST = {"n_estimators": 300, "min_samples_leaf": 3, "class_weight": "balanced", "n_jobs": -1, "random_state": SEED}
CANDIDATES = {
    "extra_trees": lambda: ExtraTreesClassifier(**FOREST),
    "random_forest": lambda: RandomForestClassifier(**FOREST),
    "logistic": lambda: make_pipeline(
        StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced")
    ),
}
DEFAULT_MODEL = "extra_trees"  # el que más veces ganó en el TFM; `futprice compare` permite revisarlo


def resolve_cuts(price: pd.Series, season: Season) -> list[int]:
    """Cortes de la temporada. En "auto", los percentiles 60 y 93 redondeados a una cifra significativa."""
    if season.price_cuts != "auto":
        return list(season.price_cuts)
    cuts = [int(float(f"{price.quantile(q):.0e}")) for q in (0.60, 0.93)]
    if cuts[0] >= cuts[1]:
        raise SeasonError("Los precios apenas varían: fija price_cuts a mano en el .toml de la temporada")
    return cuts


def to_band(price: pd.Series, cuts: list[int]) -> np.ndarray:
    return np.digitize(price, cuts)


def fit_stage(x: pd.DataFrame, y: np.ndarray, season: Season, model: str):
    if len(y) == 0 or np.bincount(y, minlength=2).min() < MIN_CLASS:
        return DummyClassifier(strategy="prior").fit(np.zeros((max(len(y), 1), 1)), y if len(y) else [0])
    return Pipeline([("prep", make_preprocessor(x, season)), ("model", CANDIDATES[model]())]).fit(x, y)


def positive_proba(stage, x: pd.DataFrame) -> np.ndarray:
    if 1 not in stage.classes_:
        return np.zeros(len(x))
    return stage.predict_proba(x)[:, list(stage.classes_).index(1)]


def fit_position(x: pd.DataFrame, band: np.ndarray, season: Season, model: str = DEFAULT_MODEL):
    above = band >= 1
    return (
        fit_stage(x, above.astype(int), season, model),
        fit_stage(x[above], (band[above] == 2).astype(int), season, model),
    )


def predict_position(stages, x: pd.DataFrame) -> np.ndarray:
    p1, p2 = (positive_proba(stage, x) for stage in stages)
    return np.column_stack([1 - p1, p1 * (1 - p2), p1 * p2])


def out_of_fold(x, band, groups, season, model=DEFAULT_MODEL, grouped=True) -> np.ndarray:
    splitter = (StratifiedGroupKFold if grouped else StratifiedKFold)(FOLDS, shuffle=True, random_state=SEED)
    probs = np.zeros((len(x), 3))
    for train, test in splitter.split(x, band >= 1, groups if grouped else None):
        stages = fit_position(x.iloc[train], band[train], season, model)
        probs[test] = predict_position(stages, x.iloc[test])
    return probs


def position_index(cards: pd.DataFrame, pos: str) -> pd.Index:
    return cards.index[cards["Pos"].map(lambda items: pos in items)]


def average(parts: list[pd.DataFrame]) -> pd.DataFrame:
    """Una carta con varias posiciones promedia lo que dice el modelo de cada una."""
    return pd.concat(parts).groupby(level=0).mean()


def summary(band: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    pred = probs.argmax(axis=1)
    return {
        "accuracy": accuracy_score(band, pred),
        "balanced_accuracy": balanced_accuracy_score(band, pred),
        "macro_f1": f1_score(band, pred, average="macro"),
    }


def baseline(band: np.ndarray) -> dict[str, float]:
    """Decir siempre el rango más frecuente."""
    return summary(band, np.tile(np.eye(3)[np.bincount(band, minlength=3).argmax()], (len(band), 1)))


def prepare(cards: pd.DataFrame, season: Season):
    priced = cards[cards["Price"].notna()]
    if priced.empty:
        raise SeasonError("Ninguna carta tiene precio: no hay nada con lo que entrenar")
    cuts = resolve_cuts(priced["Price"], season)
    usable = {}
    for pos in POSITIONS:
        idx = position_index(priced, pos)
        counts = np.bincount(to_band(priced.loc[idx, "Price"], cuts) >= 1, minlength=2)
        if len(idx) >= season.min_cards and counts.min() >= MIN_CLASS:
            usable[pos] = idx
    if not usable:
        raise SeasonError(f"Ninguna posición llega a {season.min_cards} cartas con precio (min_cards)")
    return build_features(cards, season), priced, cuts, usable


def evaluate(x, priced, cuts, usable, season, model=DEFAULT_MODEL, grouped=True):
    """Probabilidades fuera de muestra de cada carta con precio, y métricas por posición."""
    parts, per_position = [], {}
    for pos, idx in usable.items():
        band = to_band(priced.loc[idx, "Price"], cuts)
        groups = priced.loc[idx, "Name"].map(text_key).to_numpy()
        probs = out_of_fold(x.loc[idx], band, groups, season, model, grouped)
        parts.append(pd.DataFrame(probs, index=idx, columns=PROBS))
        per_position[pos] = {
            "cards": len(idx),
            **summary(band, probs),
            "baseline_accuracy": baseline(band)["accuracy"],
            "auc_first_cut": roc_auc_score(band >= 1, 1 - probs[:, 0]),
        }
    return average(parts), per_position


def train(cards: pd.DataFrame, season: Season) -> dict:
    x, priced, cuts, usable = prepare(cards, season)
    oof, per_position = evaluate(x, priced, cuts, usable, season)
    band = to_band(priced.loc[oof.index, "Price"], cuts)

    models = {}
    for pos, idx in usable.items():
        models[pos] = fit_position(x.loc[idx], to_band(priced.loc[idx, "Price"], cuts), season)

    # Con precio: predicción fuera de muestra. Sin precio: el modelo final, que nunca las ha visto.
    unpriced = cards[cards["Price"].isna()]
    parts = []
    for pos, stages in models.items():
        idx = position_index(unpriced, pos)
        if len(idx):
            parts.append(pd.DataFrame(predict_position(stages, x.loc[idx]), index=idx, columns=PROBS))
    predictions = pd.concat([oof, average(parts)]) if parts else oof
    predictions.insert(0, "CardId", cards.loc[predictions.index, "CardId"])

    metrics = {
        "season": season.name,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "model": DEFAULT_MODEL,
        "price_cuts": cuts,
        "cards": len(cards),
        "cards_with_price": len(priced),
        "cards_evaluated": len(oof),
        "overall": summary(band, oof.to_numpy()),
        "baseline": baseline(band),
        "confusion": pd.crosstab(band, oof.to_numpy().argmax(axis=1))
        .reindex(index=range(3), columns=range(3), fill_value=0)
        .to_numpy()
        .tolist(),
        "positions": per_position,
        "positions_skipped": [p for p in POSITIONS if p not in usable],
    }
    season.model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"models": models, "cuts": cuts}, season.model_dir / "model.joblib", compress=3)
    predictions.to_csv(season.model_dir / "predictions.csv", index=False)
    (season.model_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return metrics


def compare(cards: pd.DataFrame, season: Season) -> pd.DataFrame:
    """Compara los modelos candidatos y mide cuánto infla el resultado no agrupar por jugador."""
    x, priced, cuts, usable = prepare(cards, season)
    rows = {}
    for name in CANDIDATES:
        for grouped in (True, False):
            oof, _ = evaluate(x, priced, cuts, usable, season, name, grouped)
            band = to_band(priced.loc[oof.index, "Price"], cuts)
            rows[(name, "por jugador" if grouped else "aleatoria")] = summary(band, oof.to_numpy())
    rows[("siempre el más frecuente", "-")] = baseline(band)
    return pd.DataFrame(rows).T.rename_axis(["modelo", "validación"])
