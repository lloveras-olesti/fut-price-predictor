# Predictor de precios de cartas de Ultimate Team

**Estima en qué rango de precio se mueve una carta de EA FC Ultimate Team a partir de sus atributos, y se puede reentrenar para cada edición del juego sin tocar código.**

Nació como mi Trabajo de Fin de Máster sobre EA FC 24: unos notebooks que funcionaban una vez, para un año. Este repositorio es su reconstrucción como proyecto reutilizable: mismo planteamiento, con configuración por temporada, validación más estricta, tests e interfaz.

![Interfaz: consulta de una carta de EA FC 24](docs/interfaz.png)

## Probarlo

Requisitos: Windows y Python 3.11 o posterior.

```powershell
git clone https://github.com/lloveras-olesti/fut-price-predictor.git
cd fut-price-predictor
.\sync.bat demo
.\app.bat
```

La temporada `demo` usa jugadores y precios **inventados**, para poder probarlo todo sin datos de terceros. En Linux o macOS: `pip install -e .`, `python -m futprice sync demo` y `streamlit run app.py`.

La interfaz tiene tres pestañas:

- **Consultar carta**: eliges jugador y edición, y ves el rango previsto con sus probabilidades.
- **Simular carta**: partes de una carta y cambias atributos, versión o posiciones, para estimar una que aún no ha salido.
- **Calidad del modelo**: métricas, matriz de confusión y detalle por posición.

## Cómo funciona

```
data/inbox/<temporada>/*.csv
   │  collect.py    une los CSV; el dato más reciente de cada carta gana
   │  clean.py      tipos, precios, codificación, nombres y versiones
   │  features.py   variables aprendidas de los datos de la temporada
   │  train.py      por posición: ¿supera el primer corte de precio? → ¿y el segundo?
   ▼  predict.py    probabilidades por carta
app.py
```

Cada posición tiene su modelo, porque lo que encarece a un central no es lo que encarece a un delantero. Dentro de cada una se encadenan dos clasificadores `ExtraTrees`, que dan la probabilidad de tres rangos: bajo, medio y alto. Una carta con varias posiciones promedia los modelos de todas ellas.

Todo se ejecuta en local. El reentrenamiento es manual, con `sync.bat`, así que no hay servidor que mantener.

## Una temporada nueva

1. `.\sync.bat fc27` crea `seasons/fc27.toml` y la carpeta `data/inbox/fc27/`.
2. Copia ahí uno o varios CSV con las cartas.
3. Repite `.\sync.bat fc27`: importa, limpia y entrena.

Para actualizar precios más adelante basta con otro CSV que traiga `Name`, `Release`, `Rating` y `Price`. Los ficheros se leen por orden alfabético, así que conviene nombrarlos por fecha (`2026-12-23.csv`).

| Columnas | |
|---|---|
| Obligatorias | `Name`, `Release` (edición de la carta), `Rating`, `Pos` |
| Para entrenar | `Price` (vacío o 0 si no tiene precio de mercado) |
| Opcionales | `Club`, `League`, `Nation`, `Foot`, `Height`, `Skills`, `WeakFoot`, `Playstyles`, atributos… (lista en `clean.py`, ejemplo en `data/inbox/demo/`) |

Lo que cambia cada año se resuelve así:

| Cambio | Solución |
|---|---|
| Inflación del mercado | Los cortes de precio se calculan con los datos de la temporada, o se fijan en el `.toml` |
| Clubes, ligas, naciones y estilos relevantes | Se aprenden de los datos; no hay listas escritas a mano |
| Atributos que aparecen o desaparecen | Se usan solo las columnas presentes |
| Promociones nuevas | Una lista en el `.toml` |
| Otros nombres de columna | Tabla de equivalencias en el `.toml` |

## Resultados en EA FC 24

2.818 cartas con precio, recogidas en junio de 2024. Cortes en 50.000 y 500.000 monedas.

| | Modelo | Decir siempre el rango más frecuente |
|---|---|---|
| Acierto | **78,0 %** | 60,9 % |
| Acierto equilibrado entre rangos | **63,2 %** | 33,3 % |
| F1 macro | **0,66** | 0,25 |

El punto débil son las cartas más caras: detecta 67 de las 187 que valen 500.000 o más, y casi todas las que falla las coloca en el rango medio. Son pocas, y su precio depende también de cosas que los atributos no recogen, como la popularidad o la oferta.

**Por qué la validación agrupa por jugador.** Un jugador suele tener varias cartas parecidas. Si unas caen en entrenamiento y otras en prueba, el modelo reconoce al jugador en vez de valorar la carta. Con una división aleatoria, el F1 macro subiría de 0,66 a 0,72 sin que el modelo fuera mejor. Por lo mismo, la interfaz muestra para cada carta con precio la predicción de un modelo que no ha visto a ese jugador.

`python -m futprice compare <temporada>` repite la comparación entre `ExtraTrees`, `RandomForest` y regresión logística. En FC 24 quedan muy cerca; la logística detecta más cartas caras a cambio de algo de acierto global.

## Qué ha cambiado respecto al TFM

- **Error de posiciones corregido.** Se filtraba por subcadena, y buscar `LW` devolvía también los `LWB`: una de cada cuatro cartas del modelo de extremos izquierdos no era de un extremo.
- **Validación sin fuga entre cartas del mismo jugador**, como se explica arriba.
- **Fuera el identificador de jugador** como variable: era el orden alfabético del nombre.
- **Limpieza reproducible.** Había un paso manual por SQL Server, con copiar y pegar a un CSV; ahora es código con tests.
- **Porteros incluidos**, que se habían quedado a medias.

## Datos

El repositorio **no incluye datos reales ni modelos entrenados con ellos**. Tampoco un scraper: las webs de precios que revisé lo bloquean o lo prohíben en sus condiciones de uso. El punto de entrada es un CSV, y conseguirlo respetando las condiciones de la fuente queda en manos de quien lo use.

## Desarrollo

```
pip install -e .[dev]
python -m futprice sync demo
ruff check .
pytest
```

---

Proyecto personal sin relación con Electronic Arts. EA SPORTS FC y Ultimate Team son marcas de sus propietarios.
