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
.\sync.bat fc27 --full
```

Descarga las cartas en venta de valoración 80 o más con su precio, limpia los datos y reentrena.

**Cuándo actualizar: una vez por semana, los viernes a las 20:00** (hora de Barcelona). Las cartas nuevas salen los viernes a las 19:00, así que a esa hora ya están en el mercado. No hace falta hacerlo cada día. La sincronización se lanza a mano: no hay ninguna tarea programada.

La fuente es [FUT Data](https://datafluxor.com/fut-data), un servicio independiente con una API pensada para programas (EA no ofrece ninguna API pública de precios). La primera vez pide una clave, que se crea gratis en su web, en *Workspace > API access*. Se guarda fuera del repositorio, en `~/.futprice/`, o donde indique `key_file` en un `local.toml`.

El cupo gratuito es de 1.000 peticiones y cada una trae como mucho 1.000 cartas, así que el proceso está pensado para gastar lo mínimo:

| Orden | Peticiones | Qué hace |
|---|---|---|
| `.\sync.bat fc27 --full` | 3 | **La de cada viernes.** Renueva todos los precios y recoge todas las cartas nuevas (unas 2.600 en total) |
| `.\sync.bat fc27` | 1 | Renueva los 1.000 precios más atrasados. De las cartas nuevas, solo trae las de esa franja de precio |
| `.\sync.bat fc27 --offline` | 0 | Reentrena con lo ya descargado, por ejemplo tras cambiar los rangos |

A tres peticiones por semana, el cupo da para unas 330 semanas. Si el catálogo crece, `--full` gastará alguna más.

Todo queda guardado en el equipo: una descarga interrumpida continúa donde se quedó y nada se paga dos veces. `max_requests` y `min_rating` se cambian en `seasons/fc27.toml`.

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
| Más o menos detalle | `price_ranges` en el `.toml`, de 2 a 10 rangos (FC 27 usa 6; FC 24, 5) |

## Resultados en EA FC 24

Examen final de la versión 1.1 frente a la original, con 546 cartas de jugadores apartados desde el principio (2.818 cartas con precio en total, de junio de 2024):

| | Versión 1.0 | Versión 1.1 |
|---|---|---|
| Acierto con 3 rangos | 80,0 % | 81,7 % |
| Acierto con 5 rangos | 58,8 % | **77,1 %** |
| Acierto o rango de al lado, con 5 | 91,6 % | **98,7 %** |
| Error mediano del precio | no lo estimaba | **22 %** |

Decir siempre el rango más frecuente acertaría el 47,1 % con cinco rangos. La mejora con 3 rangos no es estadísticamente concluyente; con 5, sí.

### Mercado actual de EA FC 27

Con las 2.581 cartas en venta de valoración 80 o más (23 de diciembre de 2026):

| | EA FC 27, 6 rangos | EA FC 24, 5 rangos |
|---|---|---|
| Acierta el rango | **81 %** | 77 % |
| Acierta o queda al lado | **99 %** | 99 % |
| Error mediano del precio | **16 %** | 21 % |
| Decir siempre el rango más frecuente | 35 % | 45 % |

En FC 27, pasar de 5 a 6 rangos da más detalle sin perder acierto apreciable (81,6 % con 5 y 81,2 % con 6). Las fronteras quedan en 1.500, 7.100, 35.000, 140.000 y 660.000 monedas, y se recalculan en cada sincronización.

Desde la versión 1.2, el modelo tiene en cuenta lo que cuestan las otras cartas del mismo jugador, que baja algo el error en ambas temporadas. También se midieron, y se descartaron, estas ideas: penalizar el ritmo bajo por posición, reforzar los estilos+, quitar las cartas de retos, no entrenar con las de la última semana y usar otros algoritmos.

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
