"""Genera data/inbox/demo/cards.csv: jugadores, clubes y precios inventados, para probar el proyecto sin datos reales.

El precio sigue una fórmula sencilla con ruido, así que las métricas de la demo no dicen nada del mercado real.
"""

import csv
import math
import random
from pathlib import Path

from futprice.clean import DETAIL_STATS, FACE_STATS

OUT = Path(__file__).resolve().parent.parent / "data" / "inbox" / "demo" / "cards.csv"
FIRST = "Aldo Bren Caio Dario Elian Fadil Goran Hevin Ilias Joren Kato Lorn Mirko Nelo Orin Pavo Quim Rasko".split()
LAST = "Arvell Bastor Cordane Delmaro Estivo Farrun Galdor Hestic Irvane Jontal Kervo Lumaris Montev Norrad".split()
CLUBS = [f"{c} {s}" for c in ("Valmora", "Puerto Gris", "Nordhaven", "Castelbruno") for s in ("FC", "United", "City")]
LEAGUES = ["Liga Aurora", "Northern League", "Serie Costa"]
NATIONS = ["Valdoria", "Nordmark", "Isla Brava", "Karsia", "Montelar"]
RELEASES = {"Gold": 0, "Inform": 2, "Winter Boost": 4, "Team of the Season": 8}
STYLES = ["Finesse Shot", "Quick Step", "Rapid", "Intercept", "Block", "Pinged Pass", "Technical", "Aerial"]
ROLES = {
    "attack": (["ST, CF", "ST", "LW, LM", "RW, RM", "CF, ST"], [8, 8, 0, 6, -35, -2]),
    "middle": (["CM, CDM", "CM", "CAM, CM", "CDM, CM"], [-2, -2, 6, 4, -4, 0]),
    "defence": (["CB", "LB, LWB", "RB, RWB", "CB, CDM"], [0, -30, -8, -6, 6, 5]),
}


def main() -> None:
    rng = random.Random(7)
    rows = []
    for name in (f"{f} {s}" for f in FIRST for s in LAST):
        role = rng.choice(list(ROLES))
        positions, profile = ROLES[role]
        person = {
            "Name": name,
            "Pos": rng.choice(positions),
            "Nation": rng.choice(NATIONS),
            "Foot": rng.choices(["Right", "Left"], [3, 1])[0],
            "Height": round(rng.gauss(188 if role == "defence" else 180, 6)),
            "Skills": rng.randint(2, 5),
            "WeakFoot": rng.randint(2, 5),
        }
        club = rng.choice(CLUBS)
        rating0 = round(rng.triangular(76, 90, 80))
        for release in ["Gold", *rng.sample(list(RELEASES)[1:], rng.choice([0, 1, 1, 2]))]:
            rating = min(98, rating0 + RELEASES[release])
            face = [max(25, min(99, round(rating + d + rng.gauss(0, 4)))) for d in profile]
            detail = [max(20, min(99, round(face[i * 6 // len(DETAIL_STATS)] + rng.gauss(0, 4))))
                      for i in range(len(DETAIL_STATS))]  # fmt: skip
            styles = rng.sample(STYLES, rng.randint(1, 5))
            score = 0.27 * (rating - 80) + 0.07 * (face[0] - 80) + 0.25 * (person["Skills"] + person["WeakFoot"] - 7)
            price = round(6000 * math.exp(score + rng.gauss(0, 0.6)), -2)
            rows.append(
                person
                | {"Release": release, "Rating": rating, "Club": club, "League": LEAGUES[CLUBS.index(club) % 3]}
                | dict(zip(FACE_STATS + DETAIL_STATS, face + detail, strict=True))
                | {"Playstyles": ", ".join(styles), "Price": "" if rng.random() < 0.08 else int(max(price, 200))}
            )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} cartas en {OUT}")


if __name__ == "__main__":
    main()
