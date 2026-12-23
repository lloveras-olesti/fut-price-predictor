# scripts

| Script | Qué escribe |
|---|---|
| `make_demo_data.py` | `data/inbox/demo/cards.csv`, la temporada de demostración con datos sintéticos (semilla fija) |
| `experimentos.py` | `docs/experimentos_<temporada>.json`: qué aporta cada cambio del modelo y el examen final |
| `hipotesis.py` | `docs/hipotesis_<temporada>.json`: ideas sobre el precio (nombre, ritmo, estilos+, retos) medidas una a una |
| `control_muestra.py` | `docs/control_muestra.json`: FC 24 recortado al tamaño de la muestra de FC 27, para comparar temporadas |
| `informe_pdf.py` | `docs/informe-mejoras.pdf`, con las cifras de los tres anteriores y de `models/fc24/metrics.json` |
