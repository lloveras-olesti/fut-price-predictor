"""Fase 0 · Descarga: mantiene una base local con las cartas de la temporada y su precio.

Usa la API de FUT Data (https://datafluxor.com/fut-data), un servicio con acceso previsto para programas. No es
de EA, que no ofrece ninguna API pública de precios. Cada petición trae como mucho 1.000 cartas y el cupo gratuito es
de 1.000 peticiones. Por eso el catálogo se descarga una sola vez y después cada sincronización gasta una petición
en renovar los precios más atrasados.
"""

import getpass
import gzip
import json
import os
import sys
import time
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from futprice.config import Season, SeasonError, text_key

URL = "https://datafluxor.com/api/v1/fut/cards"
SIGNUP = "https://datafluxor.com/fut-data"
PAGE = 1000
BAND = 950  # deja sitio en la página para cartas nuevas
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
            with opener.open(req, timeout=180) as response:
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
            raise SeasonError(f"FUT Data respondió {e.code}: {reason}") from e
        except (TimeoutError, ValueError, KeyError) as e:  # ya se ha gastado la petición: no se repite sola
            raise SeasonError(f"FUT Data no ha dado una respuesta completa: {e}") from e
        except urllib.error.URLError as e:
            if attempt == 3:
                raise SeasonError(f"No se pudo descargar de FUT Data: {e}") from e
            time.sleep(3 * (attempt + 1))
    raise SeasonError("FUT Data sigue ocupado; inténtalo más tarde")


def _replace(path: Path, content: bytes) -> None:
    """Sustituye el fichero de una vez: si algo falla, el anterior queda intacto."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(content)
    temporary.replace(path)


class Store:
    """Base de datos local con la última respuesta de la API sobre cada carta.

    Se guarda tras cada petición: una descarga interrumpida continúa donde se quedó y nada se paga dos veces.
    """

    def __init__(self, path: Path):
        self.path, self.complete, self.cards = path, False, {}
        if path.exists():
            saved = json.loads(gzip.decompress(path.read_bytes()))
            self.complete, self.cards = saved["complete"], saved["cards"]

    def merge(self, cards: list[dict]) -> int:
        """Incorpora las cartas y devuelve cuántas eran nuevas."""
        now, before = datetime.now(UTC).isoformat(timespec="seconds"), len(self.cards)
        self.cards |= {str(c["card_id"]): c | {"seen": now} for c in cards}
        return len(self.cards) - before

    def save(self) -> None:
        content = json.dumps({"complete": self.complete, "cards": self.cards})
        _replace(self.path, gzip.compress(content.encode()))


def price_bands(store: Store) -> list[dict]:
    """Parte el mercado en franjas de precio que caben en una petición, de la más atrasada a la más reciente."""
    priced = [(p, c["seen"]) for c in store.cards.values() if (p := market_price(c))]
    priced.sort(reverse=True)
    bands, start = [], 0
    while start < len(priced):
        end = min(start + BAND, len(priced))
        while end < len(priced) and priced[end][0] == priced[end - 1][0]:
            end += 1  # un mismo precio no se reparte entre dos franjas
        seen = sorted(s for _, s in priced[start:end])
        lowest = priced[end - 1][0] if end < len(priced) else 0  # la última franja recoge también las que bajen
        band = {"min_price": lowest, "seen": seen[len(seen) // 2], "size": end - start}
        if start:
            band["max_price"] = priced[start - 1][0] - 1
        bands.append(band)
        start = end
    return sorted(bands, key=lambda b: b["seen"])  # orden estable: a igualdad, primero las caras


def update(store: Store, season: Season, key: str, max_requests: int, url: str = URL, pause: float = PAUSE) -> None:
    """Primero completa el catálogo; después renueva precios, franja a franja. Una petición por página o franja."""
    common = {"limit": PAGE, "details": 1, "priced": 1, "min_rating": season.min_rating}
    done = 0

    def ask(params: dict) -> dict:
        nonlocal done
        if done:
            time.sleep(pause)
        done += 1
        data = request(common | params, key, url)
        cards = data.get("cards") or []
        if games := {c.get("game") for c in cards} - {season.id}:
            raise SeasonError(
                f"FUT Data sirve {sorted(map(str, games))}, no {season.id}. "
                f'Si ya no cubre esta temporada, pon source = "csv" en seasons/{season.id}.toml'
            )
        return data

    while not store.complete and (not max_requests or done < max_requests):
        offset = len(store.cards)
        data = ask({"sort": "rating_desc", "offset": offset})
        cards, total = data.get("cards") or [], data.get("total", 0)
        new = store.merge(cards)
        store.complete = not new or offset + len(cards) >= total  # sin cartas nuevas no hay nada más que pagar
        store.save()
        print(f"  petición {done}: {len(store.cards)} de {total} cartas", flush=True)
    if not store.complete:
        print("  catálogo a medias: repite la sincronización, o usa --full para completarlo de una vez")
        return
    if done:
        return

    bands = price_bands(store)
    chosen = bands[: max_requests or None]
    for band in chosen:
        limits = {k: v for k, v in band.items() if k in ("min_price", "max_price")}
        cards = ask({"sort": "price_desc", "offset": 0} | limits).get("cards") or []
        new = store.merge(cards)
        store.save()
        print(f"  petición {done}: {len(cards)} precios renovados desde {band['min_price']} monedas, {new} nuevas")
    if len(chosen) < len(bands):
        print(f"  {len(bands) - len(chosen)} franjas de precio esperan su turno; --full las renueva todas")


def _pick(stats: dict | None, names: dict[str, list[str]]) -> dict[str, object]:
    found = {text_key(k): v for k, v in (stats or {}).items()}
    return {col: next((found[k] for k in keys if k in found), None) for col, keys in names.items()}


def _names(items: list[dict] | None) -> str | None:
    if items is None:
        return None
    return ", ".join(str(i.get("name") or f"id{i['id']}") for i in items)


def market_price(card: dict) -> int | None:
    """Precio actual de consola, o nada si la carta no se vende.

    Las cartas sin ninguna oferta y sin rango de precios de EA (retos, jugador del mes…) no están en el mercado,
    pero la API les da una cifra: por ejemplo, iconos de valoración 89 "a 750 monedas".
    """
    price = card.get("price") or {}
    read = (card.get("prices") or {}).get("console")
    if price.get("stale") or (read and not read.get("listings") and not read.get("range_max")):
        return None
    return price.get("lowest")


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
        "Hologram": card.get("holographic_type"),  # "pristine" es la carta firmada: otro artículo, otro precio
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
        "Price": market_price(card),
        "PriceAt": price.get("at"),
    }


def _replace(path: Path, content: bytes) -> None:
    """Sustituye el fichero de una vez: si algo falla, el anterior queda intacto."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(content)
    temporary.replace(path)


def fetch(season: Season, offline: bool = False, full: bool = False) -> pd.DataFrame:
    """Actualiza la base local y deja en la bandeja de la temporada un CSV con sus cartas."""
    store = Store(season.raw_file)
    if offline and not store.cards:
        raise SeasonError(f"No hay ninguna descarga guardada de {season.name}: sincroniza antes sin --offline")
    if not offline:
        try:
            update(store, season, get_key(season.root), 0 if full else season.max_requests)
        except KeyRejected as e:
            raise SeasonError(f"{e}\nPara poner otra, borra {key_file(season.root)} y repite la sincronización") from e
    df = pd.DataFrame([to_row(c) for c in store.cards.values() if not c.get("replaced") and not c.get("removed")])
    print(f"  {len(df)} cartas, {df['Price'].notna().sum()} en el mercado")
    empty = [c for c in [*FACE_KEYS, *DETAIL_KEYS, "Playstyles"] if df[c].isna().all()]
    if empty:
        print(f"  aviso: la fuente no trae {', '.join(empty)}")
    _replace(season.inbox / FILE_NAME, df.to_csv(index=False).encode())
    return df
