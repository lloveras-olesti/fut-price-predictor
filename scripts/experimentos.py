"""Mide, paso a paso, qué aporta cada cambio del modelo. Escribe docs/experimentos_<temporada>.json (solo cifras).

Uso: python scripts/experimentos.py fc24      (requiere haber sincronizado la temporada)

Protocolo: se aparta el 20 % de los jugadores con todas sus cartas. Las decisiones se toman con validación cruzada
en el 80 % restante; el 20 % apartado solo se usa al final, una vez, para comparar la versión 1.0 con la actual.
"""

import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from futprice.clean import load_cards
from futprice.config import POSITIONS, load_season, text_key
from futprice.features import Catalog, build_features, make_preprocessor
from futprice.train import (
    SEED,
    band_probabilities,
    fit_models,
    natural_cuts,
    player_groups,
    predict_log,
    price_scenarios,
    summary,
    to_band,
)

TFM_CUTS = [50_000, 500_000]
NEW_COLUMNS = ["Release", "Hologram", "MainPos", "ReleaseSize", "ReleaseRating", "RatingVsRelease", "DaysOut"]
BOOST = {
    "radioactive", "versusfire", "versusice", "winterwildcard", "uefaeuroptg", "uefaeuromakeyourmark",
    "copaamericaptg", "copaamericamakeyourmark",
}  # fmt: skip


# --- Versión 1.0: por posición, clasificadores ExtraTrees que no ven la edición ni la fecha ---------------------


def v1_features(cards: pd.DataFrame, x: pd.DataFrame) -> pd.DataFrame:
    old = x.drop(columns=[c for c in [*NEW_COLUMNS, *(f"Pos_{p}" for p in POSITIONS)] if c in x])
    club = cards["Club"].map(text_key)
    boost = cards["Release"].map(text_key).isin(BOOST).astype(float)
    old["Chemistry"] = np.where(club == "icons", 3.0, np.where(club == "heroes", 2.0, boost))
    return old


def v1_fit(x, y):
    model = ExtraTreesClassifier(300, min_samples_leaf=3, class_weight="balanced", n_jobs=-1, random_state=SEED)
    return make_pipeline(make_preprocessor(x), model).fit(x, y)


def v1_proba(model, x, classes: int) -> np.ndarray:
    out = np.zeros((len(x), classes))
    out[:, model.classes_] = model.predict_proba(x)
    return out


def v1_predict(cards, x, train, test, cuts) -> np.ndarray:
    """Con dos cortes, las dos etapas encadenadas de la 1.0. Con más, un clasificador de varias clases."""
    band = to_band(cards["Price"], cuts)
    total, count = np.zeros((len(test), len(cuts) + 1)), np.zeros(len(test))
    for pos in POSITIONS:
        has = cards["Pos"].map(lambda items, p=pos: p in items).to_numpy()
        tr, te = train[has[train]], has[test]
        if len(tr) < 80 or not te.any():
            continue
        xt = x.iloc[test[te]]
        if len(cuts) == 2:
            first = v1_proba(v1_fit(x.iloc[tr], (band[tr] >= 1).astype(int)), xt, 2)[:, 1]
            above = tr[band[tr] >= 1]
            top = (band[above] == 2).astype(int)
            if min(top.sum(), len(top) - top.sum()) >= 10:
                second = v1_proba(v1_fit(x.iloc[above], top), xt, 2)[:, 1]
            else:
                second = np.full(len(xt), top.mean())
            p = np.column_stack([1 - first, first * (1 - second), first * second])
        else:
            p = v1_proba(v1_fit(x.iloc[tr], band[tr]), xt, len(cuts) + 1)
        total[te] += p
        count[te] += 1
    return total / np.maximum(count, 1)[:, None]


# --- Regresiones intermedias ------------------------------------------------------------------------------------


def hgb(loss):
    return lambda: HistGradientBoostingRegressor(
        loss=loss, max_iter=600, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=10,
        l2_regularization=2.0, max_features=0.5, early_stopping=False, random_state=SEED,
    )  # fmt: skip


def regress(make, x, log_price, train, test) -> np.ndarray:
    filled = x.fillna({c: x[c].median() for c in x.select_dtypes("number")})
    return make_pipeline(make_preprocessor(filled), make()).fit(filled.iloc[train], log_price[train]).predict(
        filled.iloc[test]
    )


def one_hot(bands: np.ndarray, n: int) -> np.ndarray:
    return np.eye(n)[bands]


def main(season_id: str) -> None:
    season = load_season(season_id)
    cards = load_cards(season)
    x_all = build_features(cards, Catalog.of(cards))
    keep = cards["Price"].notna()
    cards, x = cards[keep].reset_index(drop=True), x_all[keep].reset_index(drop=True)
    price, groups = cards["Price"].to_numpy(dtype=float), player_groups(cards)
    log_price = np.log10(price)
    dev, exam = next(GroupShuffleSplit(1, test_size=0.2, random_state=2027).split(x, groups=groups))
    assert not set(groups[dev]) & set(groups[exam])
    old = v1_features(cards, x)
    cuts = {"3 (TFM)": TFM_CUTS} | {str(k): natural_cuts(cards["Price"].iloc[dev], k) for k in (3, 4, 5, 6, 7)}
    folds = [
        (dev[a], dev[b])
        for a, b in GroupKFold(5, shuffle=True, random_state=SEED).split(dev, groups=groups[dev])
    ]
    order = np.concatenate([te for _, te in folds])
    fold_id = np.concatenate([np.full(len(te), i) for i, (_, te) in enumerate(folds)])
    result = {
        "season": season.name, "cards": len(cards), "players": len(set(groups)),
        "dev_cards": len(dev), "exam_cards": len(exam), "cuts": cuts, "steps": {}, "algorithms": {},
    }  # fmt: skip

    def scores(probs_by_cut, where) -> dict:
        return {k: summary(price[where], p, cuts[k]) for k, p in probs_by_cut.items()}

    def errors(estimate, where) -> dict:
        off = estimate - log_price[where]
        return {
            "median_error": float(np.median(np.abs(10**off - 1))),
            "r2": float(1 - (off**2).sum() / ((log_price[where] - log_price[where].mean()) ** 2).sum()),
        }

    def from_estimate(estimate, where) -> dict:
        by_cut = {k: one_hot(to_band(10**estimate, c), len(c) + 1) for k, c in cuts.items()}
        return errors(estimate, where) | {"ranges": scores(by_cut, where)}

    def cv(make, features) -> np.ndarray:
        return np.concatenate([regress(make, features, log_price, tr, te) for tr, te in folds])

    def note(kind, name, value) -> None:
        result[kind][name] = value
        shown = {k: round(v["accuracy"], 3) for k, v in value["ranges"].items()}
        print(f"{name:42s} error {value.get('median_error', float('nan')):.0%}  {shown}", flush=True)

    v1 = {k: np.concatenate([v1_predict(cards, old, tr, te, c) for tr, te in folds]) for k, c in cuts.items()}
    note("steps", "Versión 1.0", {"ranges": scores(v1, order)})
    note("steps", "Estimar el precio en vez de clasificar", from_estimate(cv(hgb("squared_error"), old), order))
    note("steps", "Añadir edición, fecha y posición", from_estimate(cv(hgb("squared_error"), x), order))
    note("steps", "Minimizar el error absoluto", from_estimate(cv(hgb("absolute_error"), x), order))
    final = np.concatenate([predict_log(fit_models(x.iloc[tr], log_price[tr]), x.iloc[te]) for tr, te in folds])
    note("steps", "Promediar tres modelos", from_estimate(final, order))
    error = log_price[order] - final
    by_cut = {k: np.zeros((len(order), len(c) + 1)) for k, c in cuts.items()}
    for i in range(len(folds)):
        now, rest = fold_id == i, fold_id != i
        scenarios = price_scenarios(final[now], final[rest], error[rest])
        for k, c in cuts.items():
            by_cut[k][now] = band_probabilities(scenarios, c)
    last = errors(final, order) | {"ranges": scores(by_cut, order)}
    note("steps", "Elegir el rango más probable (versión 1.1)", last)

    ridge = lambda: make_pipeline(StandardScaler(), RidgeCV(np.logspace(0, 4, 13)))  # noqa: E731
    trees = lambda: ExtraTreesRegressor(400, min_samples_leaf=2, max_features=0.5, n_jobs=-1, random_state=SEED)  # noqa: E731
    note("algorithms", "Regresión lineal (Ridge)", from_estimate(cv(ridge, x), order))
    note("algorithms", "ExtraTrees", from_estimate(cv(trees, x), order))
    note("algorithms", "Gradient boosting", result["steps"]["Minimizar el error absoluto"])

    # ¿Ayudaría tener más cartas? Se entrena con una parte de los jugadores de cada partición.
    result["learning_curve"] = []
    rng = np.random.default_rng(SEED)
    for share in (0.25, 0.5, 0.75, 1.0):
        parts, sizes = [], []
        for tr, te in folds:
            names = np.unique(groups[tr])
            some = tr[np.isin(groups[tr], rng.choice(names, int(len(names) * share), replace=False))]
            sizes.append(len(some))
            parts.append(regress(hgb("absolute_error"), x, log_price, some, te))
        entry = from_estimate(np.concatenate(parts), order)
        point = {
            "cards": int(np.mean(sizes)),
            "median_error": entry["median_error"],
            "accuracy_5": entry["ranges"]["5"]["accuracy"],
        }
        result["learning_curve"].append(point)
        print("curva", point, flush=True)

    # Examen final con jugadores que no han intervenido en ninguna decisión.
    v1_exam = {k: v1_predict(cards, old, dev, exam, cuts[k]) for k in ("3 (TFM)", "5")}
    estimate = predict_log(fit_models(x.iloc[dev], log_price[dev]), x.iloc[exam])
    scenarios = price_scenarios(estimate, final, error)
    new_exam = {k: band_probabilities(scenarios, c) for k, c in cuts.items()}
    low, high = np.quantile(scenarios, (0.1, 0.9), axis=1)
    inside = (log_price[exam] >= low) & (log_price[exam] <= high)
    sure = new_exam["5"].max(axis=1) >= 0.7
    hit = {
        "v1_3": v1_exam["3 (TFM)"].argmax(1) == to_band(price[exam], TFM_CUTS),
        "v1_5": v1_exam["5"].argmax(1) == to_band(price[exam], cuts["5"]),
        "new_3": new_exam["3 (TFM)"].argmax(1) == to_band(price[exam], TFM_CUTS),
        "new_5": new_exam["5"].argmax(1) == to_band(price[exam], cuts["5"]),
    }
    players = pd.Series(np.arange(len(exam))).groupby(groups[exam]).apply(np.array).tolist()
    draws = [np.concatenate([players[i] for i in rng.integers(0, len(players), len(players))]) for _ in range(2000)]
    interval = lambda values: [float(v) for v in np.quantile([values[d].mean() for d in draws], (0.025, 0.975))]  # noqa: E731
    result["exam"] = {
        "v1": scores(v1_exam, exam),
        "new": scores(new_exam, exam),
        **errors(estimate, exam),
        "interval_coverage": float(inside.mean()),
        "sure_share": float(sure.mean()),
        "sure_accuracy": float(hit["new_5"][sure].mean()),
        "ci95": {k: interval(v.astype(float)) for k, v in hit.items()},
        "ci95_gain_same_3": interval(hit["new_3"].astype(float) - hit["v1_3"]),
        "ci95_gain_same_5": interval(hit["new_5"].astype(float) - hit["v1_5"]),
    }
    print(json.dumps(result["exam"], indent=1))
    out = season.root / "docs" / f"experimentos_{season.id}.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Escrito", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "fc24")
