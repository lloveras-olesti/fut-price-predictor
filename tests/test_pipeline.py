import math
import shutil

import numpy as np
import pandas as pd
import pytest

from futprice import train as train_module
from futprice.clean import clean, fix_encoding, load_cards, parse_list, parse_price, save_cards, split_words
from futprice.collect import collect
from futprice.config import ROOT, Season, SeasonError, create_season, load_season
from futprice.features import build_features
from futprice.predict import load_model, load_results, predict_card
from futprice.train import position_index, resolve_cuts, train


@pytest.fixture
def season(tmp_path) -> Season:
    s = Season(id="fc99", name="Prueba", root=tmp_path)
    s.inbox.mkdir(parents=True)
    return s


def write(season: Season, name: str, text: str) -> None:
    (season.inbox / name).write_text(text, encoding="utf-8")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("12500", 12500), ("12,500", 12500), ("1.250.000", 1250000), ("1.2M", 1200000), ("50K", 50000), ("7.5k", 7500)],
)
def test_parse_price(raw, expected):
    assert parse_price(raw) == expected


@pytest.mark.parametrize("raw", ["0", "", None, "SBC", "-5"])
def test_no_market_price_is_nan(raw):
    assert math.isnan(parse_price(raw))


def test_text_repairs():
    assert fix_encoding("AtlÃ©tico") == "Atlético"
    assert fix_encoding("Atlético") == "Atlético"
    assert split_words("LaurenJames") == "Lauren James"
    assert split_words("ScottMcTominay") == "Scott McTominay"
    assert split_words("TOTSMoments") == "TOTS Moments"
    assert split_words("Lauren James") == "Lauren James"


def test_positions_match_exactly():
    """Regresión del TFM: buscar "LW" como subcadena metía a los LWB en el modelo de extremos."""
    cards = pd.DataFrame({"Pos": [parse_list("LWB, LB"), parse_list("LW,LM")]})
    assert list(position_index(cards, "LW")) == [1]


def test_later_csv_updates_only_what_it_brings(season):
    write(season, "01.csv", "Name;Release;Rating;Pos;Price\nAna Ruiz;Gold;85;ST, CF;1000\nEva Gil;Gold;80;CB;500\n")
    write(season, "02_precios.csv", "Name,Release,Rating,Price\nana ruiz,GOLD,85,\"2,500\"\n")
    cards = clean(collect(season), season)
    assert len(cards) == 2
    ana = cards[cards["Price"] == 2500].iloc[0]
    assert ana["Pos"] == ["ST", "CF"]


def test_row_without_link_finds_its_card(season):
    write(season, "01.csv", "Link,Name,Release,Rating,Pos,Price\na/1,Ana Ruiz,Gold,85,ST,1000\n")
    write(season, "02.csv", "Name,Release,Rating,Price\nAna Ruiz,Gold,85,3000\n")
    cards = clean(collect(season), season)
    assert cards["Price"].tolist() == [3000]


def test_release_fixes_use_club_first(season):
    season.release_fixes = {"Non-Inform|Heroes": "CL Hero", "Non-Inform": "Thunderstruck"}
    write(season, "a.csv", "Name,Release,Rating,Pos,Club\nA B,Non-Inform,85,ST,Heroe\nC D,Non-Inform,85,ST,X\n")
    assert clean(collect(season), season)["Release"].tolist() == ["CL Hero", "Thunderstruck"]


def test_missing_columns_are_explained(season):
    write(season, "a.csv", "Jugador,Precio\nx,1\n")
    with pytest.raises(SeasonError, match="faltan las columnas"):
        collect(season)


def test_new_season_from_template(tmp_path):
    (tmp_path / "seasons").mkdir()
    shutil.copy(ROOT / "seasons" / "_template.toml", tmp_path / "seasons")
    s = create_season("fc27", tmp_path)
    assert (s.name, s.price_cuts, s.inbox.is_dir()) == ("EA FC 27", "auto", True)
    with pytest.raises(SeasonError):
        create_season("../fuera", tmp_path)


def test_toml_problems(tmp_path):
    (tmp_path / "seasons").mkdir()
    path = tmp_path / "seasons" / "fc99.toml"
    path.write_text('name = "Con BOM"', encoding="utf-8-sig")
    assert load_season("fc99", tmp_path).name == "Con BOM"
    path.write_text("name = ", encoding="utf-8")
    with pytest.raises(SeasonError, match="error de formato"):
        load_season("fc99", tmp_path)


def test_auto_cuts_follow_the_market(season):
    prices = pd.Series(np.geomspace(1_000, 1_000_000, 500))
    low, high = resolve_cuts(prices, season)
    low10, high10 = resolve_cuts(prices * 10, season)
    assert low < high
    assert (low10, high10) == (low * 10, high * 10)


def test_groups_never_cross_folds(monkeypatch, season):
    groups = np.repeat(np.arange(40), 3)
    x = pd.DataFrame({"i": np.arange(120)})
    band = np.tile([0, 1, 0], 40)
    seen = []

    def fake_fit(train_x, *_):
        seen.append(set(groups[train_x["i"]]))

    def fake_predict(_, test_x):
        assert not seen[-1] & set(groups[test_x["i"]])
        return np.zeros((len(test_x), 3))

    monkeypatch.setattr(train_module, "fit_position", fake_fit)
    monkeypatch.setattr(train_module, "predict_position", fake_predict)
    train_module.out_of_fold(x, band, groups, season)
    assert len(seen) == train_module.FOLDS


def test_demo_end_to_end(tmp_path):
    demo = load_season("demo")
    raw = collect(demo)  # lee del repo; todo lo que se escribe va a tmp_path
    demo.root = tmp_path
    cards = clean(raw, demo)
    save_cards(cards, demo)
    metrics = train(load_cards(demo), demo)
    assert metrics["overall"]["accuracy"] > metrics["baseline"]["accuracy"]

    results, _ = load_results(demo)
    assert len(results) == len(cards)
    probs = results[["p_low", "p_mid", "p_high"]].dropna()
    assert np.allclose(probs.sum(axis=1), 1)
    assert results.loc[results["Price"].isna(), "p_low"].notna().any()

    trained = set(metrics["positions"])
    card = cards[cards["Pos"].map(lambda p: bool(trained & set(p)))].head(1)
    assert np.allclose(predict_card(card, load_model(demo), demo).sum(axis=1), 1)


def test_optional_columns_can_disappear(season):
    """EA retiró los work rates en FC 25: su ausencia no debe romper nada."""
    write(season, "a.csv", "Name,Release,Rating,Pos,Price\nA B,Gold,85,ST,1000\n")
    x = build_features(clean(collect(season), season), season)
    assert list(x.columns) == ["Rating", "Chemistry", "PositionCount"]
