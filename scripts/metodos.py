"""¿Entrenar sin las cartas recién salidas? ¿Con qué algoritmo? Escribe docs/metodos_<temporada>.json (solo cifras).

Uso: python scripts/metodos.py fc27      (requiere haber sincronizado la temporada)

Se decide con validación cruzada repetida en el 80 % de las cartas. El 20 % restante se usa una vez, al final, para
comparar la opción elegida con la versión 1.2.
"""

import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline

from futprice.clean import load_cards
from futprice.config import load_season
from futprice.features import Catalog, PlayerHistory, build_features, card_keys, make_preprocessor
from futprice.train import natural_cuts, player_groups, to_band

SEEDS = (1, 2, 3)
BASE = "Versión 1.2"


def boosting(seed, **changes):
    options = {
        "loss": "absolute_error", "max_iter": 600, "learning_rate": 0.04, "max_leaf_nodes": 15,
        "min_samples_leaf": 10, "l2_regularization": 2.0, "max_features": 0.5,
    } | changes  # fmt: skip
    return HistGradientBoostingRegressor(early_stopping=False, random_state=seed, **options)


def fit_predict(model, x, y, xt):
    fill = {c: x[c].median() for c in x.select_dtypes("number")} if isinstance(model, ExtraTreesRegressor) else {}
    if fill:  # los árboles extra no admiten huecos: se marcan y se rellenan
        x, xt = (d.assign(NoPlayer=d["PlayerPrice"].isna() * 1.0).fillna(fill) for d in (x, xt))
    return make_pipeline(make_preprocessor(x), model).fit(x, y).predict(xt)


def trees(seed):
    return ExtraTreesRegressor(400, min_samples_leaf=2, max_features=0.5, n_jobs=-1, random_state=seed)


def predictions(cards, x, y, tr, te, seed, names) -> dict[str, np.ndarray]:
    age = x["DaysOut"].to_numpy()
    out = {}

    def table(rows):
        history = PlayerHistory(cards.iloc[rows], y[rows])
        return history.add_to(x.iloc[rows], cards.iloc[rows]), y[rows], history.add_to(x.iloc[te], cards.iloc[te])

    full = table(tr)
    for name in names:
        if name.startswith("Sin las de"):
            out[name] = fit_predict(boosting(seed), *table(tr[age[tr] > int(name.split()[3])]))
        elif name == BASE:
            out[name] = fit_predict(boosting(seed), *full)
        elif name == "Más árboles y más lentos":
            out[name] = fit_predict(boosting(seed, max_iter=1500, learning_rate=0.02), *full)
        elif name == "Árboles más grandes":
            out[name] = fit_predict(boosting(seed, max_leaf_nodes=31), *full)
        elif name == "ExtraTrees":
            out[name] = fit_predict(trees(seed), *full)
        elif name == "Mezcla de los dos":
            other = out.get("ExtraTrees", fit_predict(trees(seed), *full) if "ExtraTrees" not in out else None)
            out[name] = (out[BASE] + other) / 2
    return out


METHODS = [
    BASE, "Sin las de 7 días", "Sin las de 14 días", "Más árboles y más lentos", "Árboles más grandes",
    "ExtraTrees", "Mezcla de los dos",
]  # fmt: skip


def main(season_id: str, chosen: str | None) -> None:
    season = load_season(season_id)
    cards = load_cards(season)
    x_all, keep = build_features(cards, Catalog.of(cards)), cards["Price"].notna()
    cards, x = cards[keep].reset_index(drop=True), x_all[keep].reset_index(drop=True)
    y, players, keys = np.log10(cards["Price"].to_numpy(float)), player_groups(cards), card_keys(cards).to_numpy(object)
    cuts, recent = natural_cuts(cards["Price"], 5), x["DaysOut"].to_numpy() <= 7
    dev, exam = next(GroupShuffleSplit(1, test_size=0.2, random_state=2028).split(x, groups=keys))
    out = season.root / "docs" / f"metodos_{season.id}.json"

    def compare(errors: dict, where: np.ndarray) -> dict:
        """Cada método frente a la versión 1.2 en las mismas cartas; intervalo del 95 % remuestreando jugadores."""
        table = {}
        for part, m in {"todas": recent | True, "más de una semana": ~recent, "última semana": recent}.items():
            m, table[part] = m[where], {"cards": int(m[where].sum())}
            for name, e in errors.items():  # e: repeticiones × cartas
                d = pd.DataFrame({"p": players[where][m], "d": (np.abs(e) - np.abs(errors[BASE])).mean(axis=0)[m]})
                d = d.groupby("p").d.agg(["sum", "size"]).to_numpy()
                draws = d[np.random.default_rng(0).integers(0, len(d), (2000, len(d)))].sum(axis=1)
                real = to_band(10 ** y[where], cuts)
                hit = to_band(10 ** (e + y[where]), cuts) == real
                table[part][name] = {
                    "accuracy": float(hit[:, m].mean()),
                    "mae": float(np.abs(e[:, m]).mean()),
                    "median_error": float(np.median(np.abs(10 ** e[:, m] - 1))),
                    "mae_change_ci95": [float(v) for v in np.quantile(draws[:, 0] / draws[:, 1], (0.025, 0.975))],
                }
        for part, rows in table.items():
            print(f"\n{season.name}, {part} ({rows['cards']} cartas)")
            for name, r in rows.items():
                if name != "cards":
                    low, high = r["mae_change_ci95"]
                    print(
                        f"  {name:26s} acierto {r['accuracy']:.3f}  MAE {r['mae']:.4f} [{low:+.4f}, {high:+.4f}]"
                        f"  mediana {r['median_error']:.1%}"
                    )
        return table

    if chosen:
        result = json.loads(out.read_text(encoding="utf-8"))
        runs = [predictions(cards, x, y, dev, exam, s, [BASE, "ExtraTrees", chosen]) for s in SEEDS]
        errors = {n: np.array([r[n] - y[exam] for r in runs]) for n in (BASE, chosen)}
        result["chosen"], result["exam"] = chosen, compare(errors, exam)
    else:
        errors = {n: np.zeros((len(SEEDS), len(y))) for n in METHODS}
        for i, seed in enumerate(SEEDS):
            for a, b in GroupKFold(5, shuffle=True, random_state=seed).split(dev, groups=keys[dev]):
                for name, p in predictions(cards, x, y, dev[a], dev[b], seed, METHODS).items():
                    errors[name][i, dev[b]] = p - y[dev[b]]
        result = {"season": season.name, "cuts": cuts, "cv": compare({n: e[:, dev] for n, e in errors.items()}, dev)}
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "fc27", sys.argv[2] if len(sys.argv) > 2 else None)
