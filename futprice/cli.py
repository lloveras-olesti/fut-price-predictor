"""Línea de comandos: python -m futprice <sync|new|compare> <temporada>"""

import argparse
import sys

from futprice.clean import clean, load_cards, save_cards
from futprice.collect import collect
from futprice.config import SeasonError, create_season, list_seasons, load_season
from futprice.train import compare, train


def sync(season_id: str) -> None:
    season_id = season_id.strip().lower()
    if season_id not in list_seasons():
        season = create_season(season_id)
        raise SeasonError(
            f"Temporada nueva creada.\n  Configuración: seasons/{season.id}.toml\n"
            f"  Copia tus CSV en: {season.inbox}\n  Después vuelve a ejecutar sync.bat {season.id}"
        )
    season = load_season(season_id)
    print(f"{season.name}\n1/3 Recogida")
    raw = collect(season)
    print("2/3 Limpieza")
    cards = clean(raw, season)
    save_cards(cards, season)
    print(f"  {len(cards)} cartas, {cards['Price'].notna().sum()} con precio")
    print("3/3 Entrenamiento")
    m = train(cards, season)
    print(f"  cortes de precio: {m['price_cuts']}")
    print(
        f"  acierto de rango: {m['overall']['accuracy']:.1%} (decir siempre el más frecuente: "
        f"{m['baseline']['accuracy']:.1%})"
    )
    if m["positions_skipped"]:
        print(f"  sin datos suficientes: {', '.join(m['positions_skipped'])}")


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(prog="futprice", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in {
        "sync": "importa los CSV, limpia y reentrena",
        "new": "crea la configuración de una temporada",
        "compare": "compara modelos sobre una temporada ya sincronizada",
    }.items():
        commands.add_parser(name, help=text).add_argument("season")
    args = parser.parse_args(argv)
    try:
        if args.command == "sync":
            sync(args.season)
        elif args.command == "new":
            season = create_season(args.season)
            print(f"Creada seasons/{season.id}.toml. Copia tus CSV en {season.inbox}")
        else:
            season = load_season(args.season)
            print(compare(load_cards(season), season).round(3).to_string())
    except SeasonError as e:
        print(e, file=sys.stderr)
        return 1
    return 0
