# Predictor de precios de cartas de Ultimate Team

**Estima el precio de una carta de EA FC Ultimate Team a partir de sus características. Descarga las cartas y precios actuales de internet y se reentrena con un doble clic, temporada tras temporada.**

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

- **Consultar carta**: eliges jugador y edición, y ves el precio estimado, su intervalo y la probabilidad de cada rango.
- **Simular carta**: partes de una carta y cambias atributos, versión o posiciones, para estimar una que aún no ha salido.
- **Calidad del modelo**: métricas, matriz de confusión, peso de cada variable y detalle por posición.

## Sincronizar EA FC 27

```powershell
.\sync.bat fc27
```

Descarga cartas con su precio actual, limpia los datos y reentrena. Repítelo cuando quieras actualizar.

La fuente es [FUT Data](https://datafluxor.com/fut-data), un servicio independiente con una API pensada para programas (EA no ofrece ninguna API pública de precios). La primera vez pide una clave, que se crea gratis en su web, en *Workspace > API access*. Se guarda fuera del repositorio, en `~/.futprice/`, o donde indique `key_file` en un `local.toml`.

El cupo gratuito es de 1.000 peticiones. `max_requests`, en `seasons/fc27.toml`, decide cuántas gasta cada sincronización:

- `1`, el valor actual: las 1.000 cartas de mayor valoración.
- `0`: el catálogo completo, unas 22 peticiones. Es lo que da mejores predicciones.

`.\sync.bat fc27 --offline` reentrena con la última descarga sin gastar ninguna. Si algo falla a mitad de la descarga, se conservan los datos anteriores.

> Con la API real se ha probado una sincronización de una petición. La descarga de varias páginas está probada con un servidor local que la imita.

## Cómo funciona

```
FUT Data (internet) o tus CSV
   │  fetch.py      descarga el catálogo completo en data/inbox/<temporada>/
   │  collect.py    une los CSV; el dato más reciente de cada carta gana
   │  clean.py      tipos, precios, fechas, nombres y versiones
   │  features.py   variables aprendidas de los datos de la temporada
   │  train.py      estima el precio y calcula la probabilidad de cada rango
   ▼  predict.py    resultados para la interfaz
app.py
```

Un modelo de *gradient boosting* estima el logaritmo del precio. Los errores que comete con cartas cuyo precio no ha visto dicen cuánto fiarse de cada estimación: de ahí salen el intervalo y la probabilidad de cada rango. Las fronteras entre rangos caen en los huecos naturales del mercado de cada temporada.

Todo se ejecuta en local. El reentrenamiento es manual, así que no hay servidor que mantener.

## Otras temporadas y tus propios datos

`.\sync.bat fcXX` crea `seasons/fcXX.toml` la primera vez. Con `source = "csv"` no descarga nada: usa los CSV que copies en `data/inbox/fcXX/`. Se leen por orden alfabético, así que conviene nombrarlos por fecha.

| Columnas | |
|---|---|
| Obligatorias | `Name`, `Release` (edición de la carta), `Rating`, `Pos` |
| Para entrenar | `Price` (vacío o 0 si no tiene precio de mercado) |
| Opcionales | `AddedOn`, `Club`, `League`, `Nation`, `Height`, `Skills`, `Playstyles`, atributos… (lista en `clean.py`, ejemplo en `data/inbox/demo/`) |

Lo que cambia cada año se resuelve así:

| Cambio | Solución |
|---|---|
| Inflación del mercado | Las fronteras de precio se recalculan, o se fijan en el `.toml` |
| Promociones, clubes, ligas y estilos nuevos | Se aprenden de los datos; no hay listas escritas a mano |
| Atributos que aparecen o desaparecen | Se usan solo las columnas presentes |
| Más o menos detalle | `price_ranges` en el `.toml`, de 2 a 10 rangos |

## Resultados en EA FC 24

Examen final de la versión 1.1 frente a la original, con 546 cartas de jugadores apartados desde el principio (2.818 cartas con precio en total, de junio de 2024):

| | Versión 1.0 | Versión 1.1 |
|---|---|---|
| Acierto con 3 rangos | 80,0 % | 81,7 % |
| Acierto con 5 rangos | 58,8 % | **77,1 %** |
| Acierto o rango de al lado, con 5 | 91,6 % | **98,7 %** |
| Error mediano del precio | no lo estimaba | **22 %** |

Decir siempre el rango más frecuente acertaría el 47,1 % con cinco rangos. La mejora con 3 rangos no es estadísticamente concluyente; con 5, sí.

### Versión 1.2: el nombre del jugador

El modelo tiene en cuenta lo que cuestan las otras cartas del mismo jugador. En cartas apartadas, eso baja un 9 % el error medio de precio cuando las hay, tanto en FC 24 como en FC 27. También se probó a penalizar el ritmo bajo por posición, a reforzar los estilos+ y a quitar las cartas de retos: no cambian el resultado.

### EA FC 27

Con las 974 cartas más valoradas que tienen mercado (diciembre de 2026) acierta el 64 % con 5 rangos. Son las más difíciles: con la misma selección de FC 24 acierta el 53 %, y con el mismo número de cartas al azar, el 72 %.

El **[informe de mejoras (PDF)](docs/informe-mejoras.pdf)** explica qué aportó cada cambio, qué variables pesan más y dónde falla. Sus cifras se regeneran con `scripts/experimentos.py`.

**Cómo se evita hacer trampa al medir.** Cada carta se predice con un modelo que no ha visto su precio, ni el de su versión firmada, que lo revelaría. Sí puede ver el de otras cartas del jugador, como ocurre al usarlo. La interfaz muestra esa misma predicción y separa el acierto de los jugadores con y sin otras cartas.

## Qué ha cambiado respecto al TFM

- **Error de posiciones corregido.** Se filtraba por subcadena, y buscar `LW` devolvía también los `LWB`: una de cada cuatro cartas del modelo de extremos izquierdos no era de un extremo.
- **Validación más estricta**, como se explica arriba.
- **Fuera el identificador de jugador** como variable: era el orden alfabético del nombre.
- **Limpieza reproducible.** Había un paso manual por SQL Server, con copiar y pegar a un CSV; ahora es código con tests.
- **Porteros incluidos**, que se habían quedado a medias.

## Datos

El repositorio **no incluye datos reales ni modelos entrenados con ellos**. Cada usuario descarga los suyos con su propia clave. Tampoco hay un scraper: las webs de precios que revisé lo bloquean o lo prohíben en sus condiciones de uso.

## Desarrollo

```
pip install -e .[dev]
python -m futprice sync demo
ruff check .
pytest
```

---

Proyecto personal sin relación con Electronic Arts. EA SPORTS FC y Ultimate Team son marcas de sus propietarios.
