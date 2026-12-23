"""Fase 3 · Variables. Se aprenden de los datos de cada temporada; no hay listas de clubes o ligas escritas a mano."""

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from futprice.clean import CATEGORICAL, NUMERIC, WORK_RATES
from futprice.config import Season, text_key

WORK_RATE_VALUES = {"low": 0.0, "med": 0.5, "medium": 0.5, "high": 1.0}


def chemistry(release: str, club: str, boost: set[str]) -> int:
    """Química extra: 3 icono, 2 héroe, 1 versión con bonus, 0 el resto (codificación del TFM)."""
    if text_key(club) == "icons":
        return 3
    if text_key(club) == "heroes":
        return 2
    return int(text_key(release) in boost)


def build_features(cards: pd.DataFrame, season: Season) -> pd.DataFrame:
    """Tabla de entrada del modelo. Usa solo las columnas que la temporada trae."""
    x = pd.DataFrame(index=cards.index)
    for col in NUMERIC:
        if col in cards:
            x[col] = pd.to_numeric(cards[col], errors="coerce").astype(float)
    for col in WORK_RATES:
        if col in cards:
            x[col] = cards[col].astype("string").str.lower().map(WORK_RATE_VALUES).astype(float)
    boost = {text_key(r) for r in season.chemistry_boost}
    club = cards["Club"].fillna("") if "Club" in cards else pd.Series("", index=cards.index)
    x["Chemistry"] = [chemistry(r, c, boost) for r, c in zip(cards["Release"], club, strict=True)]
    x["PositionCount"] = cards["Pos"].str.len()
    for col in CATEGORICAL:
        if col in cards:
            x[col] = cards[col].fillna("?").astype(str).astype(object)
    for col in ("Playstyles", "PlaystylesPlus"):
        if col in cards:
            x[col] = cards[col]
    return x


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
            out[f"{col}_other"] = [float(len(set(items) - set(styles))) for items in x[col]]
        return pd.DataFrame(out, index=x.index)


def make_preprocessor(x: pd.DataFrame, season: Season) -> ColumnTransformer:
    text = [c for c in CATEGORICAL if c in x]
    lists = [c for c in ("Playstyles", "PlaystylesPlus") if c in x]
    numeric = [c for c in x if c not in text + lists and x[c].notna().any()]
    one_hot = OneHotEncoder(min_frequency=10, handle_unknown="infrequent_if_exist", sparse_output=False)
    return ColumnTransformer(
        [
            ("num", make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True)), numeric),
            ("cat", one_hot, text),
            ("styles", PlaystyleEncoder(season.playstyle_min), lists),
        ]
    )
