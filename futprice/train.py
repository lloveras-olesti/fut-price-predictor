"""Fase 4 · Entrenamiento: un modelo estima el precio y de ahí salen los rangos.

  1. Un bosque con refuerzo de gradiente estima el logaritmo del precio. Minimiza el error absoluto, así que unas
     pocas cartas carísimas no lo arrastran.
  2. Los errores que comete con jugadores que no ha visto dicen cuánto fiarse de cada estimación. Con ellos se
     calculan la probabilidad de cada rango y el intervalo de precio.

La evaluación imita el uso real: una carta nueva en un mercado donde el jugador puede tener ya otras. La versión
firmada y la normal de una misma carta van siempre juntas, porque una revelaría el precio de la otra. Los aciertos se
dan también por separado para los jugadores sin ninguna otra carta.
"""

import json
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline

from futprice.config import POSITIONS, Season, SeasonError
from futprice.features import (
    Catalog,
    PlayerHistory,
    build_features,
    card_keys,
    make_preprocessor,
    player_keys,
    variable_groups,
)

SEED = 123
FOLDS = 5
MODELS = 3  # se promedian varios modelos que solo difieren en el azar
MIN_CARDS = 200
INTERVAL = (0.10, 0.90)


def round_price(value: float, digits: int = 2) -> int:
    return int(float(f"{value:.{digits - 1}e}"))


def natural_cuts(price: pd.Series, ranges: int | list[int]) -> list[int]:
    """Fronteras entre rangos: caen entre los grupos naturales de precio, no en mitad de uno.

    Agrupa el logaritmo de los precios (k-medias en una dimensión) y corta a medio camino entre grupos vecinos.
    Solo mira precios, nunca los aciertos del modelo.
    """
    if isinstance(ranges, list):
        return list(ranges)
    logs = np.log10(price.to_numpy(dtype=float)).reshape(-1, 1)
    if len(np.unique(logs)) < ranges:
        raise SeasonError(f"Los precios apenas varían: no dan para {ranges} rangos")
    centers = np.sort(KMeans(ranges, n_init=20, random_state=0).fit(logs).cluster_centers_.ravel())
    cuts = [round_price(10**c) for c in (centers[1:] + centers[:-1]) / 2]
    if len(set(cuts)) < len(cuts):
        raise SeasonError(f"Los precios apenas varían: no dan para {ranges} rangos")
    return cuts


def to_band(price, cuts: list[int]) -> np.ndarray:
    return np.digitize(price, cuts)


def fit_models(x: pd.DataFrame, log_price: np.ndarray, models: int = MODELS) -> list:
    return [
        make_pipeline(
            make_preprocessor(x),
            HistGradientBoostingRegressor(
                loss="absolute_error",
                max_iter=600,
                learning_rate=0.04,
                max_leaf_nodes=15,
                min_samples_leaf=10,
                l2_regularization=2.0,
                max_features=0.5,
                early_stopping=False,
                random_state=SEED + i,
            ),
        ).fit(x, log_price)
        for i in range(models)
    ]


def predict_log(models: list, x: pd.DataFrame) -> np.ndarray:
    return np.mean([m.predict(x) for m in models], axis=0)


def price_scenarios(estimate: np.ndarray, past_estimate: np.ndarray, past_error: np.ndarray) -> np.ndarray:
    """Para cada estimación, los precios (log) que saldrían con los errores cometidos en estimaciones parecidas."""
    k = int(np.clip(len(past_estimate) * 0.05, 20, 250))
    order = np.argsort(past_estimate)
    middle = np.searchsorted(past_estimate[order], estimate)
    start = np.clip(middle - k // 2, 0, len(order) - k)
    return estimate[:, None] + past_error[order][start[:, None] + np.arange(k)]


def band_probabilities(scenarios: np.ndarray, cuts: list[int]) -> np.ndarray:
    bands = np.digitize(scenarios, np.log10(cuts))
    return np.column_stack([(bands == b).mean(axis=1) for b in range(len(cuts) + 1)])


def player_groups(cards: pd.DataFrame) -> np.ndarray:
    return player_keys(cards).to_numpy(dtype=object)


def cross_validate(cards: pd.DataFrame, x: pd.DataFrame, log_price: np.ndarray, cuts: list[int], models: int = MODELS):
    """Estimación, intervalo y probabilidades de cada carta, siempre con modelos que no han visto su precio."""
    groups = card_keys(cards).to_numpy(dtype=object)
    known = np.zeros(len(x), dtype=bool)
    estimate, fold = np.zeros(len(x)), np.zeros(len(x), dtype=int)
    weights: list[dict] = []
    splits = GroupKFold(FOLDS, shuffle=True, random_state=SEED).split(x, groups=groups)
    for i, (train, test) in enumerate(splits):
        history = PlayerHistory(cards.iloc[train], log_price[train])
        fitted = fit_models(history.add_to(x.iloc[train], cards.iloc[train]), log_price[train], models)
        x_test = history.add_to(x.iloc[test], cards.iloc[test])
        estimate[test] = predict_log(fitted, x_test)
        known[test] = x_test["PlayerPrice"].notna()
        fold[test] = i
        weights.append(permutation_weights(fitted, x_test, log_price[test]))
    error = log_price - estimate
    probs, low, high = np.zeros((len(x), len(cuts) + 1)), np.zeros(len(x)), np.zeros(len(x))
    for i in range(FOLDS):
        test, rest = fold == i, fold != i
        scenarios = price_scenarios(estimate[test], estimate[rest], error[rest])
        probs[test] = band_probabilities(scenarios, cuts)
        low[test], high[test] = np.quantile(scenarios, INTERVAL, axis=1)
    return estimate, probs, low, high, known, pd.DataFrame(weights).mean().to_dict()


def permutation_weights(models: list, x: pd.DataFrame, log_price: np.ndarray) -> dict[str, float]:
    """Peso de cada grupo de variables: cuánto crece el error al barajarlo entre cartas no vistas."""
    order = np.random.default_rng(SEED).permutation(len(x))
    base = np.abs(predict_log(models, x) - log_price).mean()
    weights = {}
    for name, columns in variable_groups(x).items():
        shuffled = x.copy()
        shuffled[columns] = x[columns].iloc[order].set_axis(x.index)
        weights[name] = float(np.abs(predict_log(models, shuffled) - log_price).mean() / base - 1)
    return weights


def summary(price: np.ndarray, probs: np.ndarray, cuts: list[int]) -> dict[str, float]:
    band, predicted = to_band(price, cuts), probs.argmax(axis=1)
    return {
        "accuracy": float((band == predicted).mean()),
        "within_one": float((np.abs(band - predicted) <= 1).mean()),
        "macro_f1": float(f1_score(band, predicted, average="macro")),
        "baseline_accuracy": float(np.bincount(band).max() / len(band)),
    }


def train(cards: pd.DataFrame, season: Season) -> dict:
    priced = cards[cards["Price"].notna()].reset_index(drop=True)
    if len(priced) < MIN_CARDS:
        raise SeasonError(f"Solo hay {len(priced)} cartas con precio; hacen falta al menos {MIN_CARDS}")
    price = priced["Price"].to_numpy(dtype=float)
    log_price = np.log10(price)
    cuts = natural_cuts(priced["Price"], season.price_ranges)
    catalog = Catalog.of(cards)
    x = build_features(priced, catalog)

    estimate, probs, low, high, known, weights = cross_validate(priced, x, log_price, cuts)
    players = PlayerHistory(priced, log_price)
    models = fit_models(players.add_to(x, priced), log_price)
    past = {"estimate": estimate, "error": log_price - estimate}
    bundle = {"models": models, "catalog": catalog, "players": players, "cuts": cuts, "past": past}

    # Con precio: predicción de un modelo que no ha visto el de esa carta. Sin precio: el modelo final.
    parts = [_table(priced["CardId"], estimate, probs, low, high)]
    unpriced = cards[cards["Price"].isna()].reset_index(drop=True)
    if len(unpriced):
        parts.append(predict_cards(unpriced, bundle))
    predictions = pd.concat(parts, ignore_index=True)

    band, predicted = to_band(price, cuts), probs.argmax(axis=1)
    sure = probs.max(axis=1) >= 0.7
    metrics = {
        "season": season.name,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "cuts": cuts,
        "cards": len(cards),
        "cards_with_price": len(priced),
        "overall": summary(price, probs, cuts),
        "by_player": {
            name: {"cards": int(m.sum()), **summary(price[m], probs[m], cuts)}
            for name, m in {"known": known, "new": ~known}.items()
            if m.any()
        },
        "median_error": float(np.median(np.abs(10 ** (estimate - log_price) - 1))),
        "interval_coverage": float(((log_price >= low) & (log_price <= high)).mean()),
        "sure_share": float(sure.mean()),
        "sure_accuracy": float((band == predicted)[sure].mean()) if sure.any() else None,
        "confusion": pd.crosstab(band, predicted)
        .reindex(index=range(len(cuts) + 1), columns=range(len(cuts) + 1), fill_value=0)
        .to_numpy()
        .tolist(),
        "positions": {
            pos: {"cards": int(m.sum()), **summary(price[m], probs[m], cuts)}
            for pos in POSITIONS
            if (m := priced["Pos"].map(lambda items, p=pos: p in items).to_numpy()).sum() >= 20
        },
        "weights": dict(sorted(weights.items(), key=lambda kv: -kv[1])),
    }
    season.model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, season.model_dir / "model.joblib", compress=3)
    predictions.to_csv(season.model_dir / "predictions.csv", index=False)
    (season.model_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return metrics


def _table(card_id, estimate, probs, low, high) -> pd.DataFrame:
    table = pd.DataFrame({"CardId": card_id, "Estimate": 10**estimate, "Low": 10**low, "High": 10**high})
    return pd.concat([table, pd.DataFrame(probs).add_prefix("p_")], axis=1)


def predict_cards(cards: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    x = bundle["players"].add_to(build_features(cards, bundle["catalog"]), cards)
    estimate = predict_log(bundle["models"], x)
    scenarios = price_scenarios(estimate, bundle["past"]["estimate"], bundle["past"]["error"])
    low, high = np.quantile(scenarios, INTERVAL, axis=1)
    return _table(cards["CardId"].to_numpy(), estimate, band_probabilities(scenarios, bundle["cuts"]), low, high)
