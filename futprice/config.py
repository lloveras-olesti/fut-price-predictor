"""Temporadas: todo lo que cambia de un año a otro vive en seasons/<temporada>.toml."""

import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

POSITIONS = ["GK", "CB", "LB", "RB", "LWB", "RWB", "CDM", "CM", "CAM", "LM", "RM", "LW", "RW", "CF", "ST"]


SOURCES = ["fut-data", "csv"]


class SeasonError(Exception):
    """Problema que la persona puede arreglar; el CLI lo muestra sin traza."""


def text_key(value: object) -> str:
    """Clave para comparar nombres sin depender de espacios, guiones ni mayúsculas."""
    return re.sub(r"[\W_]+", "", str(value)).lower()


@dataclass
class Season:
    id: str
    name: str
    source: str = "csv"
    max_requests: int = 0  # 0: las que haga falta
    price_ranges: int | list[int] = 5
    glued_words: bool = False
    columns: dict[str, str] = field(default_factory=dict)
    release_fixes: dict[str, str] = field(default_factory=dict)
    club_fixes: dict[str, str] = field(default_factory=dict)
    root: Path = ROOT

    @property
    def inbox(self) -> Path:
        return self.root / "data" / "inbox" / self.id

    @property
    def raw_file(self) -> Path:
        return self.root / "data" / "raw" / f"{self.id}.json.gz"

    @property
    def cards_file(self) -> Path:
        return self.root / "data" / "processed" / self.id / "cards.csv"

    @property
    def model_dir(self) -> Path:
        return self.root / "models" / self.id


def _check_id(season_id: str) -> str:
    season_id = season_id.strip().lower()
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", season_id):
        raise SeasonError(f"Nombre de temporada no válido: {season_id!r}. Usa algo como fc27.")
    return season_id


def load_season(season_id: str, root: Path = ROOT) -> Season:
    season_id = _check_id(season_id)
    path = root / "seasons" / f"{season_id}.toml"
    if not path.exists():
        raise SeasonError(f"No existe {path}. Créala con: python -m futprice new {season_id}")
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8-sig"))  # el Bloc de notas puede añadir BOM
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as e:
        raise SeasonError(f"{path.name} tiene un error de formato: {e}") from e
    try:
        season = Season(id=season_id, root=root, **raw)
    except TypeError as e:
        raise SeasonError(f"{path.name}: opción desconocida o sin nombre ({e})") from e
    if season.source not in SOURCES:
        raise SeasonError(f"{path.name}: source debe ser una de {SOURCES}")
    if not isinstance(season.max_requests, int) or season.max_requests < 0:
        raise SeasonError(f"{path.name}: max_requests debe ser un número entero (0 = sin tope)")
    ranges = season.price_ranges
    if isinstance(ranges, list):
        valid = bool(ranges) and ranges[0] > 0 and all(a < b for a, b in zip(ranges, ranges[1:], strict=False))
    else:
        valid = isinstance(ranges, int) and 2 <= ranges <= 10
    if not valid:
        raise SeasonError(f"{path.name}: price_ranges debe ser un número de 2 a 10 o una lista de precios crecientes")
    return season


def create_season(season_id: str, root: Path = ROOT) -> Season:
    season_id = _check_id(season_id)
    path = root / "seasons" / f"{season_id}.toml"
    if path.exists():
        raise SeasonError(f"{path} ya existe")
    match = re.fullmatch(r"fc(\d+)", season_id)
    name = f"EA FC {match[1]}" if match else season_id
    template = (root / "seasons" / "_template.toml").read_text(encoding="utf-8")
    path.write_text(template.replace("{name}", name), encoding="utf-8")
    season = load_season(season_id, root)
    season.inbox.mkdir(parents=True, exist_ok=True)
    return season


def list_seasons(root: Path = ROOT) -> list[str]:
    return sorted(p.stem for p in (root / "seasons").glob("*.toml") if not p.stem.startswith("_"))
