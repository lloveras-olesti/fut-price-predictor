"""La descarga, contra un servidor local que imita la API (mismos campos que su especificación pública)."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

import pytest

from futprice import fetch as f
from futprice.clean import clean
from futprice.collect import collect
from futprice.config import Season, SeasonError

KEY = "clave-de-prueba"


def card(i: int, **extra) -> dict:
    return {
        "game": "fc27", "card_id": 1000 + i, "player_id": 50 + i, "name": f"Jugador {i}", "rating": 80 + i % 10,
        "position": "ST", "rarity_name": "Gold rare", "rarity_group": "gold", "club": "RSC", "league": "Liga",
        "nation": "Spain", "stats": {"pac": 90, "sho": 80, "pas": 70, "dri": 85, "def": 40, "phy": 75}, "skills": 4,
        "weak_foot": 3, "foot": "L", "height_cm": 180, "accelerate": "Avg & Lean", "added_on": "2026-09-26",
        "price": {"lowest": 1000 * (i + 1), "at": "2026-12-23T10:00:00Z", "exact": True}, "replaced": False,
        "details": {
            "accelerate_type": "Explosive", "play_styles": [{"id": 1, "name": "Rapid"}, {"id": 2}],
            "play_styles_plus": [], "detailed_stats": {"sprint_speed": 91, "Free Kick Accuracy": 66},
        },
    } | extra  # fmt: skip


@pytest.fixture
def api(monkeypatch):
    """Servidor con guion: `api.script` son respuestas especiales previas; después sirve el catálogo."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
            server.seen.append((q, self.headers.get("X-API-Key")))
            if server.script:
                status, headers, body = server.script.pop(0)
            elif self.headers.get("X-API-Key") != KEY:
                status, headers, body = 401, {}, {"success": False, "error": "bad key"}
            else:
                start = int(q["offset"])
                page = server.cards[start : start + server.page]
                data = {"cards": page, "total": len(server.cards), "snapshot": "a" * 32}
                status, headers, body = 200, {}, {"success": True, "data": data}
            self.send_response(status)
            for k, v in headers.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.seen, server.script, server.page = [], [], 2
    server.cards = [card(i) for i in range(5)]
    server.url = f"http://127.0.0.1:{server.server_port}/cards"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    original = f.download
    monkeypatch.setattr(f, "download", lambda key, top=0: original(key, top, server.url, pause=0))
    monkeypatch.setenv("DATAFLUXOR_API_KEY", KEY)
    yield server
    server.shutdown()


@pytest.fixture
def season(tmp_path):
    return Season(id="fc27", name="EA FC 27", source="fut-data", root=tmp_path)


def test_downloads_every_page_and_maps_fields(api, season):
    f.fetch(season)
    assert [q["offset"] for q, _ in api.seen] == ["0", "2", "4"]
    assert "snapshot" not in api.seen[0][0] and api.seen[1][0]["snapshot"] == "a" * 32
    cards = clean(collect(season), season)
    assert len(cards) == 5
    row = cards.iloc[0]
    assert (row["Price"], row["Foot"], row["Club"], row["AddedOn"]) == (1000, "Left", "RSC", "2026-09-26")
    assert (row["Pace"], row["SprintSpeed"], row["FKAcc"], row["Accelerate"]) == (90, 91, 66, "Explosive")
    assert row["Playstyles"] == ["rapid", "id2"]
    assert row["PlayerId"] == "50"


def test_request_cap_and_offline_reuse(api, season):
    season.max_requests = 2
    f.fetch(season)
    assert len(api.seen) == 2 and all(q["priced"] == "1" for q, _ in api.seen)
    assert len(collect(season)) == 4
    (season.inbox / f.FILE_NAME).unlink()
    f.fetch(season, offline=True)
    assert len(api.seen) == 2 and len(collect(season)) == 4


def test_a_broken_answer_is_not_paid_twice(api, season):
    api.script = [(200, {}, {"success": True})]
    with pytest.raises(SeasonError, match="respuesta completa"):
        f.fetch(season)
    assert len(api.seen) == 1


def test_stale_or_missing_prices_and_replaced_cards(api, season):
    stale = {"lowest": 9, "at": "2026-12-01T00:00:00Z", "stale": True}
    unsold = {"console": {"listings": [], "range_min": 0, "range_max": 0}}
    sold = {"console": {"listings": [1000], "range_min": 700, "range_max": 9000}}
    api.cards = [card(0, prices=sold), card(1, price=None), card(2, price=stale), card(3, replaced=True)]
    api.cards.append(card(4, prices=unsold))
    f.fetch(season)
    cards = clean(collect(season), season)
    assert len(cards) == 4 and cards["Price"].notna().sum() == 1


def test_waits_when_asked_and_restarts_if_the_catalogue_moves(api, season):
    api.script = [(429, {"Retry-After": "0.01"}, {}), (409, {}, {"error": "snapshot expired"})]
    f.fetch(season)
    assert len(collect(season)) == 5


FAILURES = [(401, "Para poner otra, borra"), (402, "cupo"), (302, "respondió 302")]


@pytest.mark.parametrize(("status", "message"), FAILURES)
def test_failures_are_explained_and_keep_the_previous_file(api, season, status, message):
    f.fetch(season)
    before = (season.inbox / f.FILE_NAME).read_bytes()
    api.seen.clear()
    api.script = [(status, {"Location": api.url + "?offset=0"}, {"error": "x"})]
    with pytest.raises(SeasonError, match=message) as error:
        f.fetch(season)
    assert len(api.seen) == 1  # tampoco sigue redirecciones, que reenviarían la clave
    assert KEY not in str(error.value)
    assert (season.inbox / f.FILE_NAME).read_bytes() == before


def test_refuses_another_season(api, season):
    api.cards = [card(0, game="fc28")]
    with pytest.raises(SeasonError, match="no fc27"):
        f.fetch(season)


def test_key_lookup(tmp_path, monkeypatch):
    monkeypatch.delenv("DATAFLUXOR_API_KEY", raising=False)
    monkeypatch.setattr("sys.stdin.isatty", lambda: False, raising=False)
    secret = tmp_path / "secreta.txt"
    (tmp_path / "local.toml").write_text(f"key_file = '{secret}'", encoding="utf-8")
    with pytest.raises(SeasonError, match="Falta la clave"):
        f.get_key(tmp_path)
    secret.write_text("abc\n", encoding="utf-8")
    assert f.get_key(tmp_path) == "abc"
