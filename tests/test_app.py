"""Abre la interfaz sin navegador. Necesita la demo entrenada: python -m futprice sync demo"""

import pytest
from streamlit.testing.v1 import AppTest

from futprice.config import ROOT, load_season


def predictions(app: AppTest) -> list[str]:
    return [m.value for m in app.metric if m.label.startswith("Rango de precio previsto")]


@pytest.mark.skipif(not (load_season("demo").model_dir / "metrics.json").exists(), reason="demo sin sincronizar")
def test_app_predicts_or_explains_why_not():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    app.selectbox[0].select("demo").run()
    assert not app.exception
    assert len(predictions(app)) == 2  # consulta y simulación

    # Extremo derecho: en la demo no hay cartas suficientes para entrenar esa posición.
    app.selectbox(key="card_name").select("Bren Cordane").run()
    assert not app.exception
    assert len(predictions(app)) == 1
    assert "No hay cartas suficientes" in app.info[0].value
