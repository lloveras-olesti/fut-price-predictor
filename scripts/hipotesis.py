"""Pone a prueba ideas concretas sobre el precio. Escribe docs/hipotesis_<temporada>.json (solo cifras).

Uso: python scripts/hipotesis.py fc24      (requiere haber sincronizado la temporada)

Cada idea se añade sola al modelo de la versión 1.1 y se mide en dos situaciones:
  - jugador nuevo:    el modelo no ha visto ninguna carta suya;
  - jugador conocido: carta nueva de un jugador con otras cartas a la venta. La versión firmada y la normal de una
                      misma carta van siempre juntas: si no, una revelaría el precio de la otra.
Antes de empezar se aparta el 20 % de las cartas; solo se usa al final con la idea elegida.
"""

import gzip
import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from futprice.clean import load_cards
from futprice.config import load_season
from futprice.features import Catalog, PlayerHistory, build_features, card_keys
from futprice.train import fit_models, natural_cuts, player_groups, predict_log, to_band

SEEDS = (1, 2, 3)
MODELS = 1
# Ritmo mínimo que se espera en cada posición (hipótesis del autor).
MIN_PACE = {"CB": 70, "CDM": 70, "CM": 70, "CAM": 70, "ST": 80, "CF": 80} | dict.fromkeys(
    ["LB", "RB", "LWB", "RWB", "LM", "RM", "LW", "RW"], 87
)
# Ediciones de FC 24 que se obtenían por retos de plantillas: su precio es el coste del reto, no una venta.
SBC = ["SBC Special", "Flashback", "Player Moments", "Showdown Nominee", "Showdown Winner"]


def is_sbc(cards: pd.DataFrame) -> np.ndarray:
    return (cards["Release"].isin(SBC) | cards["Release"].str.contains("POTM")).to_numpy()


def add_pace(x: pd.DataFrame) -> pd.DataFrame:
    margin = x["Pace"] - x["MainPos"].map(MIN_PACE).astype(float)
    return x.assign(PaceMargin=margin, PaceLow=(margin < 0).astype(float))


class StyleScore:
    """Resume los estilos (y estilos+) en un número: cuánto se asocia cada uno a precios altos para su valoración."""

    def _matrix(self, x):
        cols = [c for c in ("PlaystylesPlus", "Playstyles") if c in x and x[c].str.len().sum()][:1]
        return np.array([[float(s in items) for s in self.styles] for items in x[cols[0]]]), cols[0]

    def fit(self, x, y):
        column = "PlaystylesPlus" if x["PlaystylesPlus"].str.len().sum() else "Playstyles"
        counts = x[column].explode().value_counts()
        self.styles = sorted(counts[counts >= 10].index)
        self.model = Ridge(10).fit(self._matrix(x)[0], self._relative(x, y))
        return self

    @staticmethod
    def _relative(x, y):
        return y - pd.Series(y, index=x.index).groupby(x["Rating"]).transform("median").to_numpy()

    def predict(self, x):
        return self.model.predict(self._matrix(x)[0])


def with_styles(x, y, xt, players):
    """La puntuación de las cartas de entrenamiento se calcula sin ellas, para no filtrar su propio precio."""
    own = np.zeros(len(x))
    for a, b in GroupKFold(5, shuffle=True, random_state=0).split(x, groups=players):
        own[b] = StyleScore().fit(x.iloc[a], y[a]).predict(x.iloc[b])
    return x.assign(StyleScore=own), xt.assign(StyleScore=StyleScore().fit(x, y).predict(xt))


def residuals(x, y, players):
    out = np.zeros(len(x))
    for a, b in GroupKFold(5, shuffle=True, random_state=0).split(x, groups=players):
        out[b] = y[b] - predict_log(fit_models(x.iloc[a], y[a], MODELS), x.iloc[b])
    return out


def shrinkage(per_card: pd.DataFrame) -> float:
    """Varianza dentro de un jugador entre varianza entre jugadores: cuántas cartas hacen falta para fiarse."""
    g = per_card.groupby("player")["r"]
    n, var = g.size(), g.var()
    within = (var * (n - 1))[n > 1].sum() / (n - 1)[n > 1].sum()
    between = max(per_card["r"].var() - within, 1e-6)
    return float(np.clip(within / between, 0.2, 20))


def premium(res, players, base_cards, target_players):
    """Cuánto más (o menos) valen las cartas de un jugador de lo que dicen sus atributos."""
    per_card = pd.DataFrame({"player": players, "card": base_cards, "r": res}).groupby(["player", "card"]).r.mean()
    per_card = per_card.reset_index()
    k = shrinkage(per_card)
    center = per_card["r"].median()
    g = (per_card["r"] - center).groupby(per_card["player"])
    return pd.Series(target_players).map(g.sum() / (g.size() + k)).fillna(0).to_numpy()


def premium_without_self(res, players, base_cards):
    """Lo mismo para las cartas de entrenamiento: cada una se mira solo con las otras cartas del jugador."""
    d = pd.DataFrame({"player": players, "card": base_cards, "r": res})
    per_card = d.groupby(["player", "card"]).r.mean().reset_index()
    k, per_card["r"] = shrinkage(per_card), per_card["r"] - per_card["r"].median()
    g = per_card.groupby("player")["r"]
    per_card["p"] = (g.transform("sum") - per_card["r"]) / (g.transform("size") - 1 + k)
    return d.merge(per_card[["card", "p"]], on="card", how="left")["p"].to_numpy()


def predict(idea, cards, x, y, players, base, tr, te, sbc):
    if idea == "Sin cartas de retos":
        tr = tr[~sbc[tr]]
    xa, xb, ya = x.iloc[tr], x.iloc[te], y[tr]
    if "Ritmo" in idea:
        xa, xb = add_pace(xa), add_pace(xb)
    if "Estilos" in idea:
        xa, xb = with_styles(xa, ya, xb, players[tr])
    if idea == "Nombre como una variable más":
        # Media del precio de las otras cartas del jugador; vacío si no tiene.
        d = pd.DataFrame({"p": players[tr], "c": base[tr], "y": ya}).groupby(["p", "c"]).y.mean().reset_index()
        g = d.groupby("p").y
        d["own"] = (g.transform("sum") - d.y) / (g.transform("size") - 1).replace(0, np.nan)
        xa = xa.assign(NamePrice=pd.Series(base[tr]).map(d.set_index("c").own).to_numpy())
        xb = xb.assign(NamePrice=pd.Series(players[te]).map(g.mean()).to_numpy())
    if idea == CHOSEN:
        history = PlayerHistory(cards.iloc[tr], ya)
        xa, xb = history.add_to(xa, cards.iloc[tr]), history.add_to(xb, cards.iloc[te])
    if "Prima" in idea:
        res = residuals(xa, ya, players[tr])
        prima = premium(res, players[tr], base[tr], players[te])
        if "variable" in idea:
            xa = xa.assign(Premium=premium_without_self(res, players[tr], base[tr]))
            xb = xb.assign(Premium=prima)
        else:
            return predict_log(fit_models(xa, ya, MODELS), xb) + prima
    return predict_log(fit_models(xa, ya, MODELS), xb)


CHOSEN = "Nombre: precio y valoración de sus otras cartas"
IDEAS = [
    "Versión 1.1",
    "Sin cartas de retos",
    "Ritmo mínimo por posición",
    "Estilos+ resumidos en una puntuación",
    "Nombre como una variable más",
    CHOSEN,
    "Prima del jugador, sumada",
    "Prima del jugador, como variable",
    "Prima sumada + Ritmo + Estilos",
]


def main(season_id: str) -> None:
    season = load_season(season_id)
    cards = load_cards(season)
    x_all = build_features(cards, Catalog.of(cards))
    keep = cards["Price"].notna()
    sbc = is_sbc(cards)
    if season.raw_file.exists():
        # En FC 27 las cartas de retos ya están fuera; para medir su efecto hay que devolverles la cifra de la API.
        raw = json.loads(gzip.decompress(season.raw_file.read_bytes()))
        listed = cards["CardId"].map({str(c["card_id"]): (c.get("price") or {}).get("lowest") for c in raw})
        sbc = (~keep & listed.notna()).to_numpy()
        cards["Price"] = cards["Price"].fillna(listed)
        keep = cards["Price"].notna()
    cards, x, sbc = cards[keep].reset_index(drop=True), x_all[keep].reset_index(drop=True), sbc[keep]
    y, players = np.log10(cards["Price"].to_numpy(dtype=float)), player_groups(cards)
    base = card_keys(cards).to_numpy(dtype=object)
    cuts = natural_cuts(cards["Price"][~sbc], 5)
    dev, exam = next(GroupShuffleSplit(1, test_size=0.2, random_state=2028).split(x, groups=base))
    others = pd.Series(base).groupby(players).transform("nunique").to_numpy() > 1
    out = season.root / "docs" / f"hipotesis_{season.id}.json"
    done = json.loads(out.read_text(encoding="utf-8"))["situations"] if out.exists() else {}
    result = {"season": season.name, "cards": len(cards), "sbc": int(sbc.sum()), "cuts": cuts, "situations": {}}
    print(season.name, len(cards), "cartas;", sbc.sum(), "de retos; fronteras", cuts)

    def score(p, where):
        off = p - y[where]
        hit = to_band(10**p, cuts) == to_band(10 ** y[where], cuts)
        return {
            "cards": len(where),
            "accuracy": float(hit.mean()),
            "mae": float(np.abs(off).mean()),
            "median_error": float(np.median(np.abs(10**off - 1))),
        }

    # Siempre se evalúa en las mismas cartas: las que están en el mercado.
    situations = {"jugador nuevo": (players, ~sbc), "jugador conocido": (base, ~sbc & others)}
    for name, (groups, valid) in situations.items():
        table, first = dict(done.get(name, {})), None
        for idea in IDEAS:
            if idea == "Sin cartas de retos" and not sbc.any():
                continue
            if name == "jugador nuevo" and "rima" in idea and "+" not in idea or "Nombre" in idea and "nuevo" in name:
                continue  # sin otras cartas del jugador, por definición no cambia nada
            if idea in table and idea != IDEAS[0]:
                continue  # medido en una ejecución anterior; borra el JSON para repetirlo
            runs = []
            for seed in SEEDS:
                p = np.full(len(y), np.nan)
                for a, b in GroupKFold(5, shuffle=True, random_state=seed).split(dev, groups=groups[dev]):
                    b = b[valid[dev[b]]]
                    # Las cartas de retos solo entran al entrenar si la idea no las quita: es la versión de partida.
                    p[dev[b]] = predict(idea, cards, x, y, players, base, dev[a], dev[b], sbc)
                runs.append(p)
            where = dev[valid[dev]]
            parts = [score(p[where], where) for p in runs]
            table[idea] = {k: float(np.mean([q[k] for q in parts])) for k in parts[0]}
            error = np.mean([np.abs(p[where] - y[where]) for p in runs], axis=0)
            first = error if first is None else first
            by_player = pd.DataFrame({"p": players[where], "d": error - first}).groupby("p").d.agg(["sum", "size"])
            rng = np.random.default_rng(0)
            draws = by_player.to_numpy()[rng.integers(0, len(by_player), (2000, len(by_player)))].sum(axis=1)
            table[idea]["mae_change_ci95"] = [float(v) for v in np.quantile(draws[:, 0] / draws[:, 1], (0.025, 0.975))]
            t = table[idea]
            low, high = t["mae_change_ci95"]
            print(
                f"{name:17s} {idea:38s} acierto {t['accuracy']:.3f}  MAE {t['mae']:.4f} "
                f"[{low:+.4f}, {high:+.4f}]  mediana {t['median_error']:.0%}",
                flush=True,
            )
        result["situations"][name] = table

    # Examen: cartas que no han intervenido en ninguna decisión sobre estas ideas.
    exam, errors, hits = exam[~sbc[exam]], {}, {}
    for idea in (IDEAS[0], CHOSEN):
        p = predict(idea, cards, x, y, players, base, dev, exam, sbc)
        errors[idea], hits[idea] = p - y[exam], to_band(10**p, cuts) == to_band(10 ** y[exam], cuts)
    known = np.isin(players[exam], players[dev])
    result["exam"] = {}
    for name, m in {"todas": known | True, "jugador conocido": known, "jugador nuevo": ~known}.items():
        gain = pd.DataFrame({"p": players[exam][m], "d": (hits[CHOSEN] * 1.0 - hits[IDEAS[0]])[m]})
        gain = gain.groupby("p").d.agg(["sum", "size"]).to_numpy()
        draws = gain[np.random.default_rng(0).integers(0, len(gain), (2000, len(gain)))].sum(axis=1)
        result["exam"][name] = {"cards": int(m.sum())} | {
            idea: {
                "accuracy": float(hits[idea][m].mean()),
                "mae": float(np.abs(errors[idea][m]).mean()),
                "median_error": float(np.median(np.abs(10 ** errors[idea][m] - 1))),
            }
            for idea in errors
        }
        result["exam"][name]["gain_ci95"] = [float(v) for v in np.quantile(draws[:, 0] / draws[:, 1], (0.025, 0.975))]
    print(json.dumps(result["exam"], indent=1, ensure_ascii=False))
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "fc24")
