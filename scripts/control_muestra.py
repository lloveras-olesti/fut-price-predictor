"""¿Por qué FC 27 acierta menos que FC 24? Recorta FC 24 a muestras del tamaño de FC 27 y mide igual.

Uso: python scripts/control_muestra.py      Escribe docs/control_muestra.json (solo cifras).
"""

import json

import numpy as np

from futprice.clean import load_cards
from futprice.config import ROOT, load_season
from futprice.features import Catalog, build_features
from futprice.train import cross_validate, natural_cuts, player_groups, summary


def measure(cards) -> dict:
    cards = cards.reset_index(drop=True)
    price = cards["Price"].to_numpy(dtype=float)
    cuts = natural_cuts(cards["Price"], 5)
    x = build_features(cards, Catalog.of(cards))
    estimate, probs, *_ = cross_validate(x, np.log10(price), player_groups(cards), cuts)
    error = float(np.median(np.abs(10**estimate / price - 1)))
    return {"cards": len(cards), "min_rating": int(cards["Rating"].min()), "median_error": error} | summary(
        price, probs, cuts
    )


def main() -> None:
    seasons = {s: load_cards(load_season(s)) for s in ("fc24", "fc27")}
    fc24, fc27 = (c[c["Price"].notna()] for c in seasons.values())
    result = {
        "FC 27, las de más valoración": measure(fc27),
        "FC 24, las de más valoración": measure(fc24.sort_values("Rating", ascending=False).head(len(fc27))),
        "FC 24, al azar": measure(fc24.sample(len(fc27), random_state=1)),
        "FC 24, todas": measure(fc24),
    }
    for name, value in result.items():
        print(name, {k: round(v, 3) for k, v in value.items()})
    (ROOT / "docs" / "control_muestra.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
