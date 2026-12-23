"""Fase 2 · Limpieza: tipos, textos y etiquetas. Sustituye a los UPDATE manuales en SQL Server del TFM."""

import re

import pandas as pd

from futprice.config import POSITIONS, Season, SeasonError, text_key

FACE_STATS = ["Pace", "Shot", "Passing", "Dribbling", "Defending", "Physique"]
DETAIL_STATS = [
    "Acceleration", "SprintSpeed", "Positioning", "Finishing", "ShotPower", "LongShots", "Volleys",
    "Penalties", "Vision", "Crossing", "FKAcc", "ShortPass", "LongPass", "Curve", "Agility", "Balance",
    "Reactions", "BallControl", "DribblingStat", "Composure", "Interceptions", "HeadingAcc", "DefAwareness",
    "StandTackle", "SlideTackle", "Jumping", "Stamina", "Strength", "Aggression",
]  # fmt: skip
NUMERIC = ["Rating", "Skills", "WeakFoot", "Height", *FACE_STATS, *DETAIL_STATS]
CATEGORICAL = ["Group", "Hologram", "Club", "League", "Nation", "Foot", "BodyType", "Accelerate"]
WORK_RATES = ["AttWR", "DefWR"]  # EA los retiró en FC 25: son opcionales, como todo lo que no es esencial
LISTS = ["Pos", "Playstyles", "PlaystylesPlus"]


def fix_encoding(text: str) -> str:
    """Repara texto UTF-8 leído como Windows-1252 ("AtlÃ©tico" -> "Atlético")."""
    try:
        return text.encode("cp1252").decode("utf-8")
    except UnicodeError:
        return text


def split_words(text: str) -> str:
    """Recupera los espacios que perdió el scraper del TFM ("LaurenJames" -> "Lauren James")."""
    if " " in text:
        return text
    text = re.sub(r"(?<=[^\W\d_A-Z])(?<!Mc)(?<!Mac)(?<!Vf)(?=[A-ZÀ-Þ])", " ", text)
    return re.sub(r"(?<=[A-Z])(?=[A-Z][a-z]{2})", " ", text)


def parse_price(value: object) -> float:
    """Acepta 12500, "12,500", "12.500", "1.2M" y "50K". Sin precio de mercado (0 o vacío) -> NaN."""
    if pd.isna(value):
        return float("nan")
    text = str(value).strip().upper().replace(" ", "")
    if match := re.fullmatch(r"(\d+(?:[.,]\d+)?)([KM])", text):
        price = float(match[1].replace(",", ".")) * {"K": 1e3, "M": 1e6}[match[2]]
    elif re.fullmatch(r"\d{1,3}([.,]\d{3})+", text):
        price = float(re.sub(r"[.,]", "", text))
    elif re.fullmatch(r"\d+(\.0+)?", text):
        price = float(text)
    else:
        return float("nan")
    return round(price) if price > 0 else float("nan")


def parse_list(value: object) -> list[str]:
    """Separa por comas. Por elemento exacto, nunca por subcadena: "LW" no debe encontrar "LWB"."""
    if pd.isna(value):
        return []
    items = (re.sub(r"[\[\]{}()\'\"]", "", x).strip() for x in re.split(r"[,/|]", str(value)))
    return list(dict.fromkeys(x for x in items if x))


def parse_date(value: object) -> object:
    """Acepta 2026-12-23 y el formato del TFM ("June6_202408:00")."""
    if pd.isna(value):
        return None
    if match := re.match(r"([A-Za-z]+)(\d{1,2})_(\d{4})", str(value)):
        value = " ".join(match.groups())
    date = pd.to_datetime(str(value), errors="coerce", utc=True)
    return None if pd.isna(date) else date.strftime("%Y-%m-%d")


def fix_release(release: str, club: str, fixes: dict[str, str]) -> str:
    """Busca primero "versión|club" y después "versión"."""
    table = {tuple(text_key(p) for p in k.split("|")): v for k, v in fixes.items()}
    key = text_key(release)
    return table.get((key, text_key(club)), table.get((key,), release))


def clean(raw: pd.DataFrame, season: Season) -> pd.DataFrame:
    if "Pos" not in raw:
        raise SeasonError("Falta la columna Pos (posiciones separadas por comas)")
    df = raw.copy()

    for col in {"Name", "Release", *CATEGORICAL} & set(df.columns):
        df[col] = df[col].map(fix_encoding, na_action="ignore")
        if season.glued_words:
            df[col] = df[col].map(split_words, na_action="ignore")
    if "Club" in df:
        df["Club"] = df["Club"].replace({"Heroe": "Heroes", "Icon": "Icons"})
        fixes = {text_key(k): v for k, v in season.club_fixes.items()}
        df["Club"] = df["Club"].map(lambda c: fixes.get(text_key(c), c), na_action="ignore")
    club = df["Club"].fillna("") if "Club" in df else pd.Series("", index=df.index)
    df["Release"] = [
        fix_release(r, c, season.release_fixes) for r, c in zip(df["Release"], club, strict=True)
    ]

    df["Price"] = df["Price"].map(parse_price) if "Price" in df else float("nan")
    for col in set(NUMERIC) & set(df.columns):
        df[col] = pd.to_numeric(df[col].str.replace(r"\s*cm$", "", regex=True), errors="coerce")
    if "AddedOn" in df:
        df["AddedOn"] = df["AddedOn"].map(parse_date)
    for col in set(LISTS) & set(df.columns):
        df[col] = df[col].map(parse_list)
    df["Pos"] = df["Pos"].map(lambda items: [p for p in map(str.upper, items) if p in POSITIONS])
    for col in {"Playstyles", "PlaystylesPlus"} & set(df.columns):
        df[col] = df[col].map(lambda items: [text_key(p) for p in items])

    valid = df["Rating"].notna() & df["Pos"].str.len().gt(0)
    if (~valid).any():
        print(f"  aviso: {(~valid).sum()} cartas sin valoración o posición reconocible; se descartan")
    ids = ["CardId", "PlayerId", "Name", "Release", "AddedOn", "Price", "PriceAt"]
    known = [*ids, *NUMERIC, *CATEGORICAL, *WORK_RATES, *LISTS]
    return df.loc[valid, [c for c in known if c in df]].reset_index(drop=True)


def save_cards(df: pd.DataFrame, season: Season) -> None:
    out = df.copy()
    for col in set(LISTS) & set(out.columns):
        out[col] = out[col].str.join(", ")
    season.cards_file.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(season.cards_file, index=False, encoding="utf-8")


def load_cards(season: Season) -> pd.DataFrame:
    if not season.cards_file.exists():
        raise SeasonError(f"{season.name} no está sincronizada: ejecuta sync.bat {season.id}")
    df = pd.read_csv(season.cards_file, dtype={"CardId": str, "PlayerId": str, "Name": str})
    for col in set(LISTS) & set(df.columns):
        df[col] = df[col].map(parse_list)
    return df
