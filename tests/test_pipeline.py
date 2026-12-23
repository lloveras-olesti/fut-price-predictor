import math
import shutil

import numpy as np
import pandas as pd
import pytest

from futprice import train as train_module
from futprice.clean import clean, fix_encoding, load_cards, parse_date, parse_price, save_cards, split_words
from futprice.collect import collect
from futprice.config import ROOT, Season, SeasonError, create_season, load_season
from futprice.features import Catalog, PlayerHistory, build_features, card_keys
from futprice.predict import load_model, load_results
from futprice.train import band_probabilities, natural_cuts, predict_cards, price_scenarios, train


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
    assert (s.name, s.source, s.price_ranges, s.inbox.is_dir()) == ("EA FC 27", "fut-data", 5, True)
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


def test_natural_cuts_follow_the_market():
    rng = np.random.default_rng(0)
    prices = pd.Series(np.concatenate([rng.normal(c, c / 20, 100) for c in (1_000, 40_000, 900_000)]))
    low, high = natural_cuts(prices, 3)
    assert 1_200 < low < 34_000 and 46_000 < high < 750_000  # en los valles, no dentro de un grupo
    assert natural_cuts(prices * 10, 3) == pytest.approx([low * 10, high * 10], rel=0.1)
    assert natural_cuts(prices, [5, 10]) == [5, 10]


def test_positions_match_exactly(season):
    """Regresión del TFM: buscar "LW" como subcadena encontraba también los "LWB"."""
    write(season, "a.csv", "Name;Release;Rating;Pos\nA B;Gold;85;LWB, LB\nC D;Gold;85;LW,LM\n")
    cards = clean(collect(season), season)
    assert build_features(cards, Catalog.of(cards))["Pos_LW"].tolist() == [0, 1]


def test_scenarios_use_errors_of_similar_cards():
    past = np.concatenate([np.linspace(2.9, 3.1, 100), np.linspace(5.9, 6.1, 100)])
    error = np.concatenate([np.full(100, 0.0), np.full(100, 0.5)])
    scenarios = price_scenarios(np.array([3.0, 6.0, 99.0]), past, error)
    assert scenarios[:, 0].tolist() == [3.0, 6.5, 99.5]
    probs = band_probabilities(scenarios, [10_000, 2_000_000])
    assert probs.tolist() == [[1, 0, 0], [0, 0, 1], [0, 0, 1]]


def player_cards():
    rows = [("A", "Gold", 80), ("A", "Gold", 80), ("A", "TOTY", 90), ("B", "Gold", 85)]
    return pd.DataFrame(rows, columns=["Name", "Release", "Rating"])


def test_player_history_never_looks_at_the_card_itself():
    cards = player_cards()  # las dos primeras son la versión normal y la firmada de una misma carta
    history = PlayerHistory(cards, np.array([3.0, 3.2, 5.0, 4.0]))
    x = history.add_to(cards[["Rating"]].astype(float), cards)
    assert x["PlayerPrice"].tolist()[:3] == pytest.approx([5.0, 5.0, 3.1])
    assert x["PlayerRatingGap"].tolist()[:3] == pytest.approx([-10, -10, 10])
    assert np.isnan(x["PlayerPrice"].iloc[3])  # jugador sin otras cartas

    new = pd.DataFrame({"Name": ["A", "C"], "Release": "Promo", "Rating": 95})
    assert history.add_to(new[["Rating"]].astype(float), new)["PlayerPrice"].tolist()[0] == pytest.approx(4.05)


def test_a_card_and_its_signed_version_never_cross_folds(monkeypatch):
    cards = pd.concat([player_cards().assign(Name=f"J{i}") for i in range(30)], ignore_index=True)
    keys, seen = card_keys(cards).to_numpy(), []
    x = cards[["Rating"]].astype(float).assign(i=np.arange(len(cards)))

    def fake_predict(_, test_x):
        assert not seen[-1] & set(keys[test_x["i"]])
        return np.zeros(len(test_x))

    monkeypatch.setattr(train_module, "fit_models", lambda tx, *_: seen.append(set(keys[tx["i"]])))
    monkeypatch.setattr(train_module, "predict_log", fake_predict)
    monkeypatch.setattr(train_module, "permutation_weights", lambda *_: {})
    train_module.cross_validate(cards, x, np.zeros(len(cards)), [10])
    assert len(seen) == train_module.FOLDS


def test_demo_end_to_end(tmp_path):
    demo = load_season("demo")
    raw = collect(demo)  # lee del repo; todo lo que se escribe va a tmp_path
    demo.root = tmp_path
    cards = clean(raw, demo)
    save_cards(cards, demo)
    metrics = train(load_cards(demo), demo)
    assert metrics["overall"]["accuracy"] > metrics["overall"]["baseline_accuracy"] + 0.2
    assert 0.7 < metrics["interval_coverage"] < 0.9

    results, _ = load_results(demo)
    assert len(results) == len(cards)
    assert np.allclose(results.filter(like="p_").sum(axis=1), 1)
    assert (results["Low"] <= results["High"]).all()
    again = predict_cards(cards[cards["Price"].isna()].reset_index(drop=True), load_model(demo))
    saved = results[results["Price"].isna()]
    assert np.allclose(again["Estimate"], saved["Estimate"])


def test_optional_columns_can_disappear(season):
    """EA retiró los work rates en FC 25: su ausencia no debe romper nada."""
    write(season, "a.csv", "Name,Release,Rating,Pos,Price\nA B,Gold,85,ST,1000\n")
    cards = clean(collect(season), season)
    x = build_features(cards, Catalog.of(cards))
    assert "DaysOut" not in x and "AttWR" not in x and x["Rating"].tolist() == [85]


def test_legacy_dates():
    assert parse_date("June6_202408:00") == "2024-06-06"
    assert parse_date("2026-12-23") == "2026-12-23"
    assert parse_date("mañana") is None
