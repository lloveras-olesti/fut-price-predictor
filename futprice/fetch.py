"""Fase 0 · Descarga: trae de internet todas las cartas de la temporada, con su precio actual.

Usa la API de FUT Data (https://datafluxor.com/fut-data), un servicio con acceso previsto para programas. No es
de EA, que no ofrece ninguna API pública de precios. Una sincronización completa gasta una petición por cada
1.000 cartas (unas 25 en FC 27); el cupo gratuito es de 1.000 peticiones.
"""

import getpass
import json
import os
import sys
import time
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

from futprice.config import Season, SeasonError, text_key

URL = "https://datafluxor.com/api/v1/fut/cards"
SIGNUP = "https://datafluxor.com/fut-data"
PAGE = 1000
PAUSE = 2.1  # el acceso gratuito admite 30 peticiones por minuto
MAX_WAIT = 120
FILE_NAME = "fut-data.csv"

FACE_KEYS = {
    "Pace": ["pac", "pace", "div", "diving"],
    "Shot": ["sho", "shooting", "shot", "han", "handling"],
    "Passing": ["pas", "passing", "kic", "kicking"],
    "Dribbling": ["dri", "dribbling", "ref", "reflexes"],
    "Defending": ["def", "defending", "spe", "speed"],
    "Physique": ["phy", "physical", "physicality", "pos", "positioning"],
}
DETAIL_KEYS = {
    "Acceleration": ["acceleration"],
    "SprintSpeed": ["sprintspeed"],
    "Positioning": ["positioning", "attpositioning", "attackingpositioning", "attposition"],
    "Finishing": ["finishing"],
    "ShotPower": ["shotpower"],
    "LongShots": ["longshots", "longshot"],
    "Volleys": ["volleys"],
    "Penalties": ["penalties"],
    "Vision": ["vision"],
    "Crossing": ["crossing"],
    "FKAcc": ["fkaccuracy", "fkacc", "freekickaccuracy", "freekick"],
    "ShortPass": ["shortpass", "shortpassing"],
    "LongPass": ["longpass", "longpassing"],
    "Curve": ["curve"],
    "Agility": ["agility"],
    "Balance": ["balance"],
    "Reactions": ["reactions"],
    "BallControl": ["ballcontrol"],
    "DribblingStat": ["dribbling"],
    "Composure": ["composure"],
    "Interceptions": ["interceptions"],
    "HeadingAcc": ["headingaccuracy", "headingacc", "heading"],
    "DefAwareness": ["defawareness", "defensiveawareness", "defaware", "marking"],
    "StandTackle": ["standingtackle", "standtackle"],
    "SlideTackle": ["slidingtackle", "slidetackle"],
    "Jumping": ["jumping"],
    "Stamina": ["stamina"],
    "Strength": ["strength"],
    "Aggression": ["aggression"],
}


class KeyRejected(SeasonError):
    pass


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Una redirección reenviaría la clave a otra dirección."""

    def redirect_request(self, *args, **kwargs):
        return None


def key_file(root: Path) -> Path:
    """Fichero con la clave. Se puede cambiar en local.toml con  key_file = "ruta"  (local.toml no se publica)."""
    local = root / "local.toml"
    if local.exists():
        path = tomllib.loads(local.read_text(encoding="utf-8-sig")).get("key_file")
        if path:
            return Path(path).expanduser()
    return Path.home() / ".futprice" / "datafluxor.key"


def get_key(root: Path) -> str:
    if key := os.environ.get("DATAFLUXOR_API_KEY", "").strip():
        return key
    path = key_file(root)
    if path.exists() and (key := path.read_text(encoding="utf-8-sig").strip()):
        return key
    help_text = f"Consigue una clave gratuita en {SIGNUP} (Workspace > API access)."
    if not sys.stdin.isatty():
        raise SeasonError(f"Falta la clave de FUT Data. {help_text}\nGuárdala en {path}")
    print(f"  Falta la clave de FUT Data. {help_text}")
    key = getpass.getpass("  Pégala aquí (no se verá) y pulsa Intro: ").strip()
    if not key:
        raise SeasonError("Sin clave no se puede descargar nada")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(key + "\n", encoding="utf-8")
    print(f"  Guardada en {path}")
    return key


def request(params: dict, key: str, url: str = URL) -> dict:
    """Una petición. Espera y repite solo cuando el servidor lo pide (429 y 503)."""
    opener = urllib.request.build_opener(_NoRedirect)
    req = urllib.request.Request(
        f"{url}?{urllib.parse.urlencode(params)}",
        headers={"X-API-Key": key, "User-Agent": "fut-price-predictor/1.1", "Accept": "application/json"},
    )
    for attempt in range(4):
        try:
            with opener.open(req, timeout=90) as response:
                return json.load(response)["data"]
        except urllib.error.HTTPError as e:
            try:
                body = json.load(e)
            except ValueError:
                body = {}
            reason = body.get("error") or e.reason
            if e.code in (429, 503) and attempt < 3:
                wait = float(e.headers.get("Retry-After") or body.get("retry_after_seconds") or 10)
                if wait <= MAX_WAIT:
                    time.sleep(wait)
                    continue
            if e.code == 401:
                raise KeyRejected(f"FUT Data no acepta la clave: {reason}") from e
            if e.code in (402, 403):
                raise SeasonError(f"FUT Data: tu cupo o tu plan no permite la petición ({reason})") from e
            if e.code == 409:
                raise SnapshotExpired from e
            raise SeasonError(f"FUT Data respondió {e.code}: {reason}") from e
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as e:
            if attempt == 3:
                raise SeasonError(f"No se pudo descargar de FUT Data: {e}") from e
            time.sleep(3 * (attempt + 1))
    raise SeasonError("FUT Data sigue ocupado; inténtalo más tarde")


class SnapshotExpired(Exception):
    """El catálogo cambió a mitad de la descarga y hay que empezar de nuevo."""


def download(key: str, url: str = URL, pause: float = PAUSE) -> list[dict]:
    """Todas las páginas de una misma foto del catálogo, sin cartas repetidas."""
    cards: dict[int, dict] = {}
    params = {"limit": PAGE, "details": 1, "sort": "rating_desc", "offset": 0}
    while True:
        data = request(params, key, url)
        page = data.get("cards") or []
        cards |= {c["card_id"]: c for c in page}
        total = data.get("total", 0)
        params["offset"] += len(page)
        print(f"  {min(params['offset'], total)} de {total} cartas", flush=True)
        if not page or params["offset"] >= total:
            break
        if data.get("snapshot"):
            params["snapshot"] = data["snapshot"]
        time.sleep(pause)
    if len(cards) < total * 0.99:
        raise SeasonError(f"Descarga incompleta: {len(cards)} de {total} cartas. No se ha cambiado nada")
    return list(cards.values())


def _pick(stats: dict | None, names: dict[str, list[str]]) -> dict[str, object]:
    found = {text_key(k): v for k, v in (stats or {}).items()}
    return {col: next((found[k] for k in keys if k in found), None) for col, keys in names.items()}


def _names(items: list[dict] | None) -> str | None:
    if items is None:
        return None
    return ", ".join(str(i.get("name") or f"id{i['id']}") for i in items)


def to_row(card: dict) -> dict[str, object]:
    details = card.get("details") or {}
    printed = card.get("accelerate") or ""  # la API mezcla aquí tipo de cuerpo y AcceleRATE
    price = card.get("price") or {}
    return {
        "Link": card["card_id"],
        "PlayerId": card.get("player_id") or None,
        "Name": card.get("name"),
        "Release": card.get("rarity_name") or card.get("rarity"),
        "Group": card.get("rarity_group"),
        "Rating": card.get("rating"),
        "Pos": card.get("position"),
        "Club": card.get("club"),
        "League": card.get("league"),
        "Nation": card.get("nation"),
        "Skills": card.get("skills") or None,
        "WeakFoot": card.get("weak_foot") or None,
        "Foot": {"R": "Right", "L": "Left"}.get(card.get("foot"), card.get("foot")),
        "Height": card.get("height_cm") or None,
        "BodyType": printed if "&" in printed else None,
        "Accelerate": details.get("accelerate_type") or None,
        "AddedOn": card.get("added_on"),
        "Playstyles": _names(details.get("play_styles")),
        "PlaystylesPlus": _names(details.get("play_styles_plus")),
        **_pick(card.get("stats"), FACE_KEYS),
        **_pick(details.get("detailed_stats"), DETAIL_KEYS),
        "Price": None if price.get("stale") else price.get("lowest"),
        "PriceAt": price.get("at"),
    }


def fetch(season: Season) -> pd.DataFrame:
    """Descarga la temporada y sustituye su CSV de una vez: si algo falla, el anterior queda intacto."""
    key = get_key(season.root)
    try:
        cards = download(key)
    except SnapshotExpired:
        print("  el catálogo cambió durante la descarga; empiezo de nuevo")
        try:
            cards = download(key)
        except SnapshotExpired as e:
            raise SeasonError("El catálogo está cambiando; inténtalo en unos minutos") from e
    except KeyRejected as e:
        raise SeasonError(f"{e}\nPara poner otra, borra {key_file(season.root)} y repite la sincronización") from e
    games = {c.get("game") for c in cards}
    if games != {season.id}:
        raise SeasonError(
            f"FUT Data sirve {sorted(map(str, games))}, no {season.id}. "
            f'Si ya no cubre esta temporada, pon source = "csv" en seasons/{season.id}.toml'
        )
    df = pd.DataFrame([to_row(c) for c in cards if not c.get("replaced") and not c.get("removed")])
    print(f"  {len(df)} cartas, {df['Price'].notna().sum()} con precio actual")
    empty = [c for c in [*FACE_KEYS, *DETAIL_KEYS, "Playstyles"] if df[c].isna().all()]
    if empty:
        print(f"  aviso: la fuente no trae {', '.join(empty)}")
    season.inbox.mkdir(parents=True, exist_ok=True)
    temporary = season.inbox / (FILE_NAME + ".tmp")
    df.to_csv(temporary, index=False, encoding="utf-8")
    temporary.replace(season.inbox / FILE_NAME)
    return df
