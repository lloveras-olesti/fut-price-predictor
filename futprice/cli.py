"""Línea de comandos: python -m futprice <sync|new> <temporada>"""

import argparse
import sys

from futprice.clean import clean, save_cards
from futprice.collect import collect
from futprice.config import SeasonError, create_season, list_seasons, load_season
from futprice.fetch import fetch
from futprice.predict import format_price
from futprice.train import train


def sync(season_id: str, offline: bool = False, full: bool = False) -> None:
    season_id = season_id.strip().lower()
    if season_id not in list_seasons():
        create_season(season_id)
        print(f"Temporada nueva: configuración en seasons/{season_id}.toml")
    season = load_season(season_id)
    print(season.name)
    if season.source == "fut-data":
        print("Base local, sin conexión" if offline else "Descarga de FUT Data")
        fetch(season, offline, full)
    print("1/3 Recogida")
    raw = collect(season)
    print("2/3 Limpieza")
    cards = clean(raw, season)
    save_cards(cards, season)
    print(f"  {len(cards)} cartas, {cards['Price'].notna().sum()} con precio")
    print("3/3 Entrenamiento")
    m = train(cards, season)
    o = m["overall"]
    print(f"  {len(m['cuts']) + 1} rangos, con fronteras en {', '.join(format_price(c) for c in m['cuts'])}")
    print(f"  acierta el rango: {o['accuracy']:.1%} (decir siempre el más frecuente: {o['baseline_accuracy']:.1%})")
    print(f"  acierta o se queda al lado: {o['within_one']:.1%} · error mediano de precio: {m['median_error']:.0%}")


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(prog="futprice", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in {
        "sync": "descarga o importa las cartas, limpia y reentrena",
        "new": "crea la configuración de una temporada",
    }.items():
        commands.add_parser(name, help=text).add_argument("season")
    mode = commands.choices["sync"].add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="reentrena con la base local, sin gastar peticiones")
    mode.add_argument("--full", action="store_true", help="descarga o renueva todas las cartas, sin tope de peticiones")
    args = parser.parse_args(argv)
    try:
        if args.command == "sync":
            sync(args.season, args.offline, args.full)
        else:
            season = create_season(args.season)
            print(f"Creada seasons/{season.id}.toml")
    except SeasonError as e:
        print(e, file=sys.stderr)
        return 1
    return 0
