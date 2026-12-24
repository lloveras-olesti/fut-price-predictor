"""Compone docs/informe-mejoras.pdf con las cifras de los otros scripts y del último entrenamiento de FC 24 y FC 27.

Uso: python scripts/informe_pdf.py      (necesita `pip install playwright` y `playwright install chromium`)
"""

import html
import json

from playwright.sync_api import sync_playwright

from futprice.config import ROOT
from futprice.predict import band_labels, format_price

BLUE, GRAY, INK, MUTED = "#257de0", "#b4b4b4", "#191919", "#666666"
E = json.loads((ROOT / "docs/experimentos_fc24.json").read_text(encoding="utf-8"))
M = json.loads((ROOT / "models/fc24/metrics.json").read_text(encoding="utf-8"))
X = E["exam"]
E27 = json.loads((ROOT / "docs/experimentos_fc27.json").read_text(encoding="utf-8"))
HYPOTHESES = [json.loads((ROOT / f"docs/hipotesis_{s}.json").read_text(encoding="utf-8")) for s in ("fc24", "fc27")]
METHODS = [json.loads((ROOT / f"docs/metodos_{s}.json").read_text(encoding="utf-8")) for s in ("fc24", "fc27")]
M27 = json.loads((ROOT / "models/fc27/metrics.json").read_text(encoding="utf-8"))
R24, R27 = len(M["cuts"]) + 1, len(M27["cuts"]) + 1


def pct(v: float, digits: int = 1) -> str:
    return f"{v * 100:.{digits}f} %".replace(".", ",")


def bars(rows: list[tuple[str, float, str, str]], top: float, title: str, label_width: int = 250) -> str:
    """Barras horizontales: (etiqueta, valor, color, texto del valor)."""
    width, step = 640, 27
    plot = width - label_width - 70
    out = [f'<svg viewBox="0 0 {width} {len(rows) * step + 4}" role="img" aria-label="{html.escape(title)}">']
    for i, (label, value, color, text) in enumerate(rows):
        y, w = i * step + 4, max(1.5, plot * max(value, 0) / top)
        r = min(4, w / 2)
        out.append(
            f'<text x="{label_width - 10}" y="{y + 14}" text-anchor="end" fill="{INK}">{html.escape(label)}</text>'
            f'<path d="M{label_width},{y} h{w - r} a{r},{r} 0 0 1 {r},{r} v{18 - 2 * r} a{r},{r} 0 0 1 -{r},{r} '
            f'h-{w - r} z" fill="{color}"/>'
            f'<text x="{label_width + w + 7}" y="{y + 14}" fill="{INK}">{text}</text>'
        )
    out.append(f'<line x1="{label_width}" x2="{label_width}" y1="0" y2="{len(rows) * step}" stroke="#d0d0d0"/></svg>')
    return f"<figure><figcaption>{html.escape(title)}</figcaption>{''.join(out)}</figure>"


def table(head: list[str], rows: list[list[str]], strong: int | None = None) -> str:
    h = "".join(f"<th>{c}</th>" for c in head)
    body = "".join(
        f"<tr{' class=strong' if i == strong else ''}>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>"
        for i, r in enumerate(rows)
    )
    return f"<table><thead><tr>{h}</tr></thead><tbody>{body}</tbody></table>"


def signed(value: float, digits: int = 1) -> str:
    return f"{value * 100:+.{digits}f}".replace(".", ",").replace("-", "−")


def main() -> None:
    old3, new5, old5 = X["v1"]["3 (TFM)"], X["new"]["5"], X["v1"]["5"]
    gain5 = new5["accuracy"] - old5["accuracy"]
    low5, high5 = (round(v * 100) for v in X["ci95_gain_same_5"])
    legend = f'<p class="legend"><i style="background:{GRAY}"></i>Versión 1.0 <i style="background:{BLUE}"></i>Versión 1.1</p>'
    exam = bars(
        [
            ("3 rangos del TFM · 1.0", old3["accuracy"], GRAY, pct(old3["accuracy"])),
            ("3 rangos del TFM · 1.1", X["new"]["3 (TFM)"]["accuracy"], BLUE, pct(X["new"]["3 (TFM)"]["accuracy"])),
            ("5 rangos · 1.0", old5["accuracy"], GRAY, pct(old5["accuracy"])),
            ("5 rangos · 1.1", new5["accuracy"], BLUE, pct(new5["accuracy"])),
        ],
        1,
        f"Cartas con el rango acertado en el examen final ({E['exam_cards']} cartas)",
    )
    steps = bars(
        [
            (name, s["ranges"]["5"]["accuracy"], GRAY if i == 0 else BLUE, pct(s["ranges"]["5"]["accuracy"]))
            for i, (name, s) in enumerate(E["steps"].items())
        ],
        1,
        "Acierto con 5 rangos al acumular cada cambio (validación cruzada)",
        275,
    )
    weights = bars(
        [(k, v, BLUE, f"+{v * 100:.0f} %".replace("+-", "−")) for k, v in M["weights"].items() if v >= 0.005],
        max(M["weights"].values()),
        "Cuánto crece el error al barajar cada grupo de variables",
        215,
    )
    negligible = ", ".join(k.lower() for k, v in M["weights"].items() if v < 0.005)
    ranges = table(
        ["Rangos", "Fronteras (monedas)", "Acierta", "Acierta o queda al lado", "Decir siempre el más frecuente"],
        [
            [k, " · ".join(format_price(c) for c in E["cuts"][k]), pct(s["accuracy"]), pct(s["within_one"]),
             pct(s["baseline_accuracy"])]
            for k, s in X["new"].items() if k != "3 (TFM)"
        ],
        strong=2,
    )  # fmt: skip
    algorithms = table(
        ["Algoritmo, con las mismas variables", "Error mediano de precio", "Acierto con 5 rangos"],
        [[k, pct(v["median_error"], 0), pct(v["ranges"]["5"]["accuracy"])] for k, v in E["algorithms"].items()],
        strong=len(E["algorithms"]) - 1,
    )
    labels = band_labels(M["cuts"])
    confusion = table(
        ["Real ↓ · Previsto →", *labels], [[label, *map(str, row)] for label, row in zip(labels, M["confusion"], strict=True)]
    )
    sources = table(
        ["Fuente", "Qué encontré", "¿Se usa?"],
        [
            ["EA (oficial)", "No ofrece ninguna API pública de precios. Su API de comunidad es solo para socios aprobados.", "No es posible"],
            ["FUTWIZ (la del TFM)", "Bloquea los programas con un desafío anti-bot.", "No"],
            ["FUTBIN, FUT.GG, FUTZIP", "Sus condiciones prohíben la extracción automática de datos.", "No"],
            ["FUT Data", "API pensada para programas. Anuncia unas 22.000 cartas de FC 27 y 1.000 peticiones gratis.", "<b>Sí</b>"],
        ],
    )  # fmt: skip
    x27 = E27["exam"]
    low27, high27 = (round(v * 100) for v in x27["ci95_gain_same_5"])
    seasons = table(
        ["Validación cruzada", "Cartas", "Acierta", "Acierta o queda al lado", "Error mediano de precio"],
        [
            [name, format_price(m["cards"]), pct(m["accuracy"]), pct(m["within_one"]), error]
            for season, metrics in ((f"FC 27, {R27} rangos", M27), (f"FC 24, {R24} rangos", M))
            for name, m, error in (
                (season, metrics["overall"] | {"cards": metrics["cards_with_price"]}, pct(metrics["median_error"], 0)),
                ("— jugadores con otras cartas", metrics["by_player"]["known"], ""),
                ("— única carta del jugador", metrics["by_player"]["new"], ""),
            )
        ],
        strong=0,
    )
    recent = table(
        ["Error medio de precio al excluirlas", "En las demás cartas", "En las de la última semana"],
        [
            [m["season"], *(
                f"{signed(part['Sin las de 7 días']['mae'] / part['Versión 1.2']['mae'] - 1)} %"
                for part in (m["cv"]["más de una semana"], m["cv"]["última semana"])
            )]
            for m in METHODS[::-1]
        ],
    )
    contest = table(
        ["Error medio de precio frente a la versión 1.2", "FC 24", "FC 27"],
        [
            [name, *(f"{signed(m['cv']['todas'][name]['mae'] / m['cv']['todas']['Versión 1.2']['mae'] - 1)} %" for m in METHODS)]
            for name in ("Árboles más grandes", "Más árboles y más lentos", "Mezcla de los dos", "ExtraTrees")
        ]
        + [["Árboles más grandes, en el examen final", *(
            f"{signed(m['exam']['todas']['Árboles más grandes']['mae'] / m['exam']['todas']['Versión 1.2']['mae'] - 1)} %"
            for m in METHODS
        )]],
    )
    curve27 = table(
        ["Cartas de entrenamiento, FC 27", "Error mediano de precio", "Acierto con 5 rangos"],
        [[format_price(p["cards"]), pct(p["median_error"], 0), pct(p["accuracy_5"])] for p in E27["learning_curve"]],
    )
    chosen = "Nombre: precio y valoración de sus otras cartas"
    shown = {
        chosen: "Nombre del jugador, a través de sus otras cartas",
        "Ritmo mínimo por posición": "Penalizar el ritmo bajo según la posición",
        "Estilos+ resumidos en una puntuación": "Dar más peso a los estilos+ más valiosos",
        "Sin cartas de retos": "Quitar las cartas de retos (SBC)",
    }

    def change(h: dict, idea: str) -> str:
        s = h["situations"]["jugador conocido"]
        base, (low, high) = s["Versión 1.1"]["mae"], s[idea]["mae_change_ci95"]
        value = f"{(s[idea]['mae'] / base - 1) * 100:+.1f} % (de {low / base * 100:+.1f} a {high / base * 100:+.1f})"
        return value.replace(".", ",").replace("-", "−")

    ideas = table(
        ["Idea", "Error en FC 24", "Error en FC 27", "¿Se incorpora?"],
        [[text, *(change(h, k) for h in HYPOTHESES), "<b>Sí</b>" if k == chosen else "No"] for k, text in shown.items()],
        strong=0,
    )
    exam12 = table(
        ["Examen final", "Cartas", "Error medio, 1.1 → 1.2", "Acierto, 1.1 → 1.2"],
        [
            [f"{h['season']}, {who}", str(e["cards"]), f"{(e[chosen]['mae'] / e['Versión 1.1']['mae'] - 1) * 100:+.0f} %"
             .replace("-", "−"), f"{pct(e['Versión 1.1']['accuracy'])} → {pct(e[chosen]['accuracy'])}"]
            for h in HYPOTHESES
            for who, e in h["exam"].items() if who != "todas"
        ],
    )
    page = f"""<!doctype html><html lang="es"><meta charset="utf-8"><title>Informe de mejoras</title><style>
@page {{ size: A4; margin: 18mm 17mm }}
body {{ font: 10.3pt/1.5 "Segoe UI", system-ui, sans-serif; color: {INK}; margin: 0 }}
h1 {{ font-size: 21pt; line-height: 1.2; margin: 0 0 2mm }} h2 {{ font-size: 14pt; margin: 8mm 0 2mm; break-after: avoid }}
p, ul {{ margin: 0 0 3mm }} li {{ margin-bottom: 1mm }} .sub, .note {{ color: {MUTED} }} .note {{ font-size: 9pt }}
.tiles {{ display: flex; gap: 5mm; margin: 5mm 0 }} .tiles div {{ flex: 1; border: 1px solid #dcdcdc; border-radius: 6px; padding: 3mm 4mm }}
.tiles b {{ display: block; font-size: 20pt; font-weight: 600; line-height: 1.25 }} .tiles span {{ color: {MUTED}; font-size: 9pt }}
figure {{ margin: 3mm 0 4mm; break-inside: avoid }} figcaption {{ font-weight: 600; margin-bottom: 2mm }}
svg {{ width: 100%; font: 12px "Segoe UI", system-ui, sans-serif }}
.legend {{ font-size: 9pt; color: {MUTED}; margin: 0 }} .legend i {{ display: inline-block; width: 9px; height: 9px; border-radius: 2px; margin: 0 5px 0 0 }}
.legend i + i, .legend i:nth-of-type(2) {{ margin-left: 12px }}
table {{ width: 100%; border-collapse: collapse; margin: 2mm 0 4mm; font-size: 9.3pt; break-inside: avoid }}
th {{ text-align: left; font-weight: 600; border-bottom: 1.5px solid {INK}; padding: 1.5mm 2mm 1.5mm 0; vertical-align: bottom }}
td {{ border-bottom: 1px solid #e2e2e2; padding: 1.5mm 2mm 1.5mm 0; vertical-align: top }} .strong td {{ font-weight: 600 }}
</style><body>
<h1>Predictor de precios de Ultimate Team: mejoras y resultados</h1>
<p class="sub">Informe de resultados. {format_price(M27["cards_with_price"])} cartas de EA FC 27 (23 de diciembre de 2026) y {format_price(M["cards_with_price"])} de EA FC 24 (junio de 2024), todas con precio.</p>
<div class="tiles">
<div><b>{R27} rangos</b><span>de precio en FC 27 y {R24} en FC 24, en lugar de 3</span></div>
<div><b>{pct(M27["overall"]["accuracy"], 0)}</b><span>acierta el rango en FC 27; en FC 24, el {pct(M["overall"]["accuracy"], 0)}</span></div>
<div><b>{pct(M27["overall"]["within_one"], 0)}</b><span>acierta en FC 27, o se queda en el rango de al lado</span></div>
</div>
<p>El modelo ya trabaja con el mercado real de FC 27: todas las cartas en venta de valoración 80 o más. Descargarlas costó tres peticiones,
y la primera sincronización con el proceso nuevo gastó una. La última idea probada, entrenar sin las cartas de la última semana, empeora el resultado.</p>

<h2>Resultados actuales</h2>
{seasons}
<p>Los {R27} rangos de FC 27 se separan en {" · ".join(format_price(c) for c in M27["cuts"])} monedas.</p>
<p>Los jugadores con varias cartas aciertan menos porque suelen tener ediciones especiales y caras, que son las difíciles. Las cartas únicas son
a menudo oros corrientes de precio bajo. Por la misma razón, la primera prueba con las 1.000 cartas más valoradas daba peor resultado.</p>
<ul><li><b>Frente a la versión 1.0, en FC 27 y con 5 rangos:</b> con {E27["exam_cards"]} cartas de jugadores apartados, la 1.1 acierta el {pct(x27["new"]["5"]["accuracy"], 0)} y la 1.0 el {pct(x27["v1"]["5"]["accuracy"], 0)}:
entre {low27} y {high27} puntos de ventaja, con un 95 % de confianza.</li>
<li><b>Precios falsos eliminados.</b> El servicio da un precio a cartas que no se venden, como iconos «a 750 monedas». Se quedan sin precio.</li>
<li><b>Carta firmada:</b> se trata como un artículo distinto, porque tiene otro precio.</li></ul>
{curve27}

<h2>¿Quitar las cartas de la última semana?</h2>
{recent}
<p>No conviene. El resto de cartas no mejora, y las recientes se predicen mucho peor, porque el modelo deja de conocer las promociones
nuevas. Su precio sí fluctúa más: en unas dos horas cambió un 5,2 % de mediana, frente al 3,5 % del resto. Pero eso es poco al lado del error del
modelo, así que enseñan más de lo que confunden.</p>

<h2>Versión 1.2: el nombre del jugador</h2>
<p>La versión 1.2 tiene en cuenta lo que cuestan las otras cartas del mismo jugador. Todas las de Mbappé, por ejemplo, valen bastante
más de lo que dicen sus atributos. De las cuatro ideas probadas es la que más baja el error, aunque la mejora es
pequeña.</p>
{ideas}
<p class="note">Cambio del error medio del precio (en escala logarítmica) frente a la versión 1.1, en jugadores con otras cartas a la venta.
Validación cruzada repetida tres veces. Entre paréntesis, intervalo del 95 %: si contiene el cero, puede ser azar.</p>
<ul><li><b>Ritmo:</b> es cierto que un ritmo bajo abarata la carta, pero el modelo ya lo aprende del ritmo y la posición. En FC 27 apunta a una mejora mínima que no se repite en FC 24.</li>
<li><b>Estilos+:</b> ocurre lo mismo. FC 24 no los distingue en los datos, así que ahí se probó con los estilos normales.</li>
<li><b>Retos (SBC):</b> las de FC 27 sin mercado ya estaban fuera. En FC 24 quitar 140 cartas no cambia nada; se identificaron por el nombre de la edición.</li>
<li><b>Precio cero:</b> nunca han entrado en el entrenamiento, en ninguna versión.</li></ul>
{exam12}
<p>Por separado, cada medida podría deberse al azar. Se incorpora porque el error baja en las dos temporadas, tanto en la validación como en el examen,
cuando el jugador tiene otras cartas. Una carta firmada y su versión normal nunca se usan para predecirse entre sí.</p>

<h2>De la versión 1.0 a la 1.1: examen final en FC 24</h2>
<p>Antes de empezar aparté al 20 % de los jugadores, con todas sus cartas. Solo se usaron al final, para comparar las dos versiones.</p>
{legend}{exam}
<ul><li><b>Con 5 rangos, la mejora es sólida:</b> {gain5 * 100:.0f} puntos, con un intervalo de confianza del 95 % de {low5} a {high5}.</li>
<li><b>Con los 3 rangos del TFM no es concluyente:</b> la diferencia es pequeña y su intervalo incluye el cero.</li>
<li><b>El modelo sabe cuándo fiarse:</b> en el {pct(X["sure_share"], 0)} de las cartas da a un rango un 70 % o más, y ahí acierta el {pct(X["sure_accuracy"], 0)}.</li>
<li><b>El intervalo de precio es honesto:</b> debía contener el precio real 8 de cada 10 veces y lo hizo el {pct(X["interval_coverage"], 0)}.</li></ul>

<h2>Qué hizo mejorar a la versión 1.1</h2>
{steps}
<p>Casi toda la ganancia viene de los datos, no del algoritmo. La versión 1.0 apenas usaba la edición de la
carta e ignoraba su fecha de salida. La edición es decisiva: dos cartas parecidas pueden valer muy distinto según la promoción. Los demás cambios:</p>
<ul><li><b>Estimar el precio</b> y deducir el rango, en vez de clasificar directamente. Así el modelo sabe que 90.000 está más cerca de 100.000 que de 5.000.</li>
<li><b>Un solo modelo para todas las posiciones</b>, que aprende de todas las cartas a la vez, en lugar de quince con pocas cartas cada uno.</li>
<li><b>Minimizar el error absoluto</b>, para que unas pocas cartas carísimas no lo arrastren. Baja el error mediano del 30 % al 23 %.</li>
<li><b>Fronteras en los huecos del mercado.</b> El corte de 50.000 del TFM caía en plena aglomeración: el 16 % de las cartas valía entre 40.000 y 50.000. Las nuevas se calculan solo con los precios.</li></ul>
<h2>Qué pesa en el precio (FC 24)</h2>
{weights}
<p>La edición y la valoración mandan. No aportan nada apreciable: {negligible}. En el caso de la posición, es probable que
los atributos ya la delaten. Estos pesos indican de qué se sirve el modelo, no qué causa el precio.</p>

<h2>Cuántos rangos usar</h2>
{ranges}
<p>La tabla es de FC 24, donde cinco es el equilibrio elegido: con seis o siete el acierto cae más rápido. <b>En FC 27 se usan seis</b>, porque aciertan
prácticamente lo mismo que cinco ({pct(x27["new"]["6"]["accuracy"], 0)} y {pct(x27["new"]["5"]["accuracy"], 0)} en su examen) y dan más detalle. Se cambia con una línea, <code>price_ranges</code>,
en el fichero de la temporada. Las fronteras se recalculan con el mercado de cada año.</p>

<h2>Dónde sigue fallando (FC 24)</h2>
{confusion}
<p class="note">Versión 1.2, validación cruzada con todas las cartas de FC 24. En número de cartas.</p>
<p>El segundo rango es el más difícil: muchas de sus cartas se confunden con el tercero, el más poblado. Las más caras tienden a
quedarse cortas, probablemente porque influyen la popularidad del jugador y la oferta, que los datos no recogen.</p>

<h2>Algoritmos comparados</h2>
{algorithms}
<p>Con el nombre del jugador ya incluido, volví a comparar variantes en las dos temporadas:</p>
{contest}
<p>Los árboles más grandes parecían algo mejores, pero el examen final no lo confirmó en FC 27, así que se mantiene el modelo actual.
Antes probé también CatBoost, más variables derivadas y combinaciones de varios modelos. Empataban con el elegido, que es más sencillo y no
añade dependencias.</p>

<h2>Sincronización desde internet</h2>
{sources}
<p>FUT Data es un servicio independiente, no de EA. El cupo gratuito es de 1.000 peticiones; después cuesta desde 29 dólares al mes. Cada petición trae
como mucho 1.000 cartas, y la descarga de todo el mercado en una sola es exclusiva de un plan de pago. El proceso está pensado para gastar lo mínimo:</p>
<ul><li><b>El catálogo se descarga una sola vez</b> y se guarda en el equipo. Si se interrumpe, continúa donde se quedó.</li>
<li><b>Solo cartas de valoración 80 o más:</b> unas 2.600 de las 21.353 con precio. Las demás son cartas corrientes, que supongo baratas; no las he descargado para comprobarlo.</li>
<li><b>Actualización semanal, los viernes a las 20:00</b> (hora de Barcelona), una hora después de que salgan las cartas nuevas. No hace falta hacerla cada día.
Con <code>--full</code> gasta tres peticiones, renueva todos los precios y recoge todas las cartas nuevas.</li>
<li><b>La sincronización corta gasta una petición:</b> renueva los 1.000 precios más atrasados y solo trae las cartas nuevas de esa franja de precio.</li>
<li><b><code>--offline</code></b> reentrena sin gastar ninguna.</li></ul>

<h2>Cómo se ha medido</h2>
<ul><li><b>Datos de FC 27:</b> las comparaciones usan el catálogo tal como se descargó; los resultados actuales, el de dos horas después, ya sincronizado.</li>
<li><b>Versiones 1.0 y 1.1:</b> todas las cartas de un jugador caen en el mismo lado, entrenamiento o prueba.</li>
<li><b>Versión 1.2:</b> se imita el uso real. Se predice una carta sin ver su precio, pero sí el de las otras del jugador. Es una situación algo más fácil, así que sus cifras no se
comparan directamente con las anteriores; la tabla de la versión 1.2 mide las dos en las mismas condiciones.</li>
<li>En FC 24, las decisiones de la 1.1 se tomaron con validación cruzada en {format_price(E["dev_cards"])} cartas; el examen usa otras {E["exam_cards"]}.</li>
<li>Con 5 rangos, la versión 1.0 se evalúa con su mismo clasificador, ampliado de tres clases a cinco.</li>
<li>Los ajustes de la versión 1.0 sí se eligieron viendo todas las cartas, lo que en todo caso la favorece en la comparación.</li>
<li>Las cifras se regeneran con <code>scripts/experimentos.py</code>, <code>scripts/hipotesis.py</code> y <code>scripts/metodos.py</code>, y este documento con <code>scripts/informe_pdf.py</code>.</li></ul>
</body></html>"""
    out = ROOT / "docs" / "informe-mejoras.pdf"
    footer = '<div style="font:8px Segoe UI;color:#666;width:100%;text-align:center"><span class="pageNumber"></span></div>'
    with sync_playwright() as p:
        browser = p.chromium.launch()
        tab = browser.new_page()
        tab.set_content(page)
        tab.pdf(
            path=str(out), prefer_css_page_size=True, print_background=True, display_header_footer=True,
            header_template="<span></span>", footer_template=footer,
        )  # fmt: skip
        browser.close()
    print("Escrito", out)


if __name__ == "__main__":
    main()
