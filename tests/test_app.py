"""Abre la interfaz sin navegador. Necesita la demo entrenada: python -m futprice sync demo"""

import pytest
from streamlit.testing.v1 import AppTest

from futprice.config import ROOT, load_season


@pytest.mark.skipif(not (load_season("demo").model_dir / "metrics.json").exists(), reason="demo sin sincronizar")
def test_app_predicts_and_simulates():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    app.selectbox[0].select("demo").run()
    app.selectbox(key="card_name").select("Bren Cordane").run()
    assert not app.exception
    ranges = [m.value for m in app.metric if m.label.startswith("Rango de precio previsto")]
    prices = [m.value for m in app.metric if m.label == "Precio estimado"]
    assert len(ranges) == len(prices) == 2  # consulta y simulación

    # Cambiar la versión de la carta simulada cambia su precio.
    version = next(s for s in app.selectbox if s.label == "Versión")
    version.select("Team of the Season" if version.value != "Team of the Season" else "Gold").run()
    assert not app.exception
    assert [m.value for m in app.metric if m.label == "Precio estimado"][1] != prices[1]
