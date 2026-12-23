"""Fase 3 · Variables. Se aprenden de los datos de cada temporada; no hay listas escritas a mano."""

from dataclasses import dataclass

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

from futprice.clean import CATEGORICAL, NUMERIC, WORK_RATES
from futprice.config import POSITIONS

WORK_RATE_VALUES = {"low": 0.0, "med": 0.5, "medium": 0.5, "high": 1.0}
TEXT = ["Release", "MainPos", *CATEGORICAL]
STYLES = ["Playstyles", "PlaystylesPlus"]


@dataclass
class Catalog:
    """Lo que se sabe del conjunto de cartas sin mirar ningún precio."""

    releases: pd.DataFrame  # por edición: cuántas cartas tiene y su valoración mediana
    today: pd.Timestamp | None  # fecha de la carta más reciente

    @classmethod
    def of(cls, cards: pd.DataFrame) -> "Catalog":
        releases = cards.groupby("Release")["Rating"].agg(["size", "median"])
        today = pd.to_datetime(cards["AddedOn"]).max() if "AddedOn" in cards else None
        return cls(releases, None if pd.isna(today) else today)


def build_features(cards: pd.DataFrame, catalog: Catalog) -> pd.DataFrame:
    """Tabla de entrada del modelo. Usa solo las columnas que la temporada trae."""
    x = pd.DataFrame(index=cards.index)
    for col in NUMERIC:
        if col in cards:
            x[col] = pd.to_numeric(cards[col], errors="coerce").astype(float)
    for col in WORK_RATES:
        if col in cards:
            x[col] = cards[col].astype("string").str.lower().map(WORK_RATE_VALUES).astype(float)
    x["ReleaseSize"] = cards["Release"].map(catalog.releases["size"]).astype(float)
    x["ReleaseRating"] = cards["Release"].map(catalog.releases["median"]).astype(float)
    x["RatingVsRelease"] = x["Rating"] - x["ReleaseRating"]
    if catalog.today is not None:
        x["DaysOut"] = (catalog.today - pd.to_datetime(cards["AddedOn"])).dt.days.astype(float)
    x["PositionCount"] = cards["Pos"].str.len().astype(float)
    for pos in POSITIONS:
        x[f"Pos_{pos}"] = [float(pos in items) for items in cards["Pos"]]
    x["Release"] = cards["Release"].astype(object)
    x["MainPos"] = cards["Pos"].str[0].astype(object)
    for col in CATEGORICAL:
        if col in cards:
            x[col] = cards[col].fillna("?").astype(str).astype(object)
    for col in STYLES:
        if col in cards:
            x[col] = cards[col]
    return x


def variable_groups(x: pd.DataFrame) -> dict[str, list[str]]:
    """Variables que se estudian juntas al medir su peso, porque dicen lo mismo de varias formas."""
    faces_and_details = [c for c in NUMERIC if c in x and c not in ("Rating", "Skills", "WeakFoot", "Height")]
    groups = {
        "Edición de la carta": ["Release", "Group", "ReleaseSize", "ReleaseRating"],
        "Holograma o firma": ["Hologram"],
        "Valoración": ["Rating", "RatingVsRelease"],
        "Atributos (ritmo, tiro…)": faces_and_details,
        "Días desde que salió": ["DaysOut"],
        "Posiciones": ["MainPos", "PositionCount", *(f"Pos_{p}" for p in POSITIONS)],
        "Liga": ["League"],
        "Club": ["Club"],
        "Nación": ["Nation"],
        "Estilos de juego": STYLES,
        "Filigranas y pierna mala": ["Skills", "WeakFoot", "Foot"],
        "Físico (altura, cuerpo)": ["Height", "BodyType", "Accelerate"],
        "Implicación (work rates)": WORK_RATES,
    }
    present = {name: [c for c in cols if c in x] for name, cols in groups.items()}
    return {name: cols for name, cols in present.items() if cols}


class PlaystyleEncoder(TransformerMixin, BaseEstimator):
    """Una columna por estilo frecuente, más un recuento de los poco frecuentes."""

    def __init__(self, min_count: int = 20):
        self.min_count = min_count

    def fit(self, x: pd.DataFrame, y=None):
        self.styles_ = []
        for col in x.columns:
            counts = x[col].explode().value_counts()
            self.styles_.append(sorted(counts[counts >= self.min_count].index))
        return self

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for col, styles in zip(x.columns, self.styles_, strict=True):
            for style in styles:
                out[f"{col}_{style}"] = [float(style in items) for items in x[col]]
            out[f"{col}_count"] = [float(len(items)) for items in x[col]]
        return pd.DataFrame(out, index=x.index)


def make_preprocessor(x: pd.DataFrame) -> ColumnTransformer:
    text = [c for c in TEXT if c in x]
    lists = [c for c in STYLES if c in x]
    numeric = [c for c in x if c not in text + lists]
    one_hot = OneHotEncoder(
        min_frequency=8, max_categories=80, handle_unknown="infrequent_if_exist", sparse_output=False
    )
    return ColumnTransformer(
        [("num", "passthrough", numeric), ("cat", one_hot, text), ("styles", PlaystyleEncoder(), lists)]
    )
