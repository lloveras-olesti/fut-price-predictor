"""Fase 1 · Recogida: une los CSV de data/inbox/<temporada>/ en una sola tabla de cartas.

Los ficheros se leen por orden alfabético y el último valor no vacío gana. Así un CSV posterior puede traer
solo Name, Release, Rating y Price para actualizar precios sin repetir los atributos.
"""

from pathlib import Path

import pandas as pd

from futprice.config import Season, SeasonError, text_key

KEY_COLUMNS = ["Name", "Release", "Rating"]


def read_csv(path: Path, season: Season) -> pd.DataFrame:
    try:
        text_header = path.open(encoding="utf-8-sig").readline()
        separator = max(";,\t", key=text_header.count)
        df = pd.read_csv(path, sep=separator, dtype=str, encoding="utf-8-sig", skipinitialspace=True)
    except (UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as e:
        raise SeasonError(f"{path.name}: no se puede leer como CSV en UTF-8 ({e})") from e
    df = df.rename(columns=lambda c: c.strip()).rename(columns=season.columns)
    if repeated := sorted(set(df.columns[df.columns.duplicated()])):
        raise SeasonError(f"{path.name}: columnas repetidas {repeated}")
    if missing := [c for c in KEY_COLUMNS if c not in df]:
        raise SeasonError(f"{path.name}: faltan las columnas {missing}. Mira [columns] en {season.id}.toml")
    return df.apply(lambda s: s.str.strip()).replace("", pd.NA)


def collect(season: Season) -> pd.DataFrame:
    files = sorted(season.inbox.glob("*.csv"))
    if not files:
        raise SeasonError(f"No hay ningún CSV en {season.inbox}")
    df = pd.concat([read_csv(f, season) for f in files], ignore_index=True)
    incomplete = df[KEY_COLUMNS].isna().any(axis=1)
    if incomplete.any():
        print(f"  aviso: {incomplete.sum()} filas sin nombre, versión o valoración; se descartan")
        df = df[~incomplete]

    natural = df[KEY_COLUMNS].map(text_key).agg("|".join, axis=1)
    if "Link" in df:
        # Una fila sin Link se asocia a la carta que coincide en nombre, versión y valoración, si es única.
        links = df["Link"].groupby(natural).agg(lambda s: list(s.dropna().unique()))
        unique = links[links.str.len() == 1].str[0]
        ambiguous = df["Link"].isna() & natural.map(links.str.len()).gt(1)
        if ambiguous.any():
            print(f"  aviso: {ambiguous.sum()} filas sin Link valen para varias cartas; se descartan")
            df, natural = df[~ambiguous], natural[~ambiguous]
        key = df["Link"].fillna(natural.map(unique)).fillna(natural)
    else:
        key = natural
    merged = df.groupby(key.rename("CardId"), sort=False).last().reset_index()
    print(f"  {len(files)} CSV, {len(df)} filas -> {len(merged)} cartas")
    return merged
