"""Compone docs/informe-mejoras.pdf con las cifras de scripts/experimentos.py y del último entrenamiento de FC 24.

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
CONTROL = json.loads((ROOT / "docs/control_muestra.json").read_text(encoding="utf-8"))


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
    curve = table(
        ["Cartas de entrenamiento", "Error mediano de precio", "Acierto con 5 rangos"],
        [[format_price(p["cards"]), pct(p["median_error"], 0), pct(p["accuracy_5"])] for p in E["learning_curve"]],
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
    control = table(
        ["Muestra", "Cartas", "Valoración mínima", "Error mediano de precio", "Acierto con 5 rangos"],
        [
            [k, format_price(v["cards"]), str(v["min_rating"]), pct(v["median_error"], 0), pct(v["accuracy"])]
            for k, v in CONTROL.items()
        ],
        strong=0,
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
    page = f"""<!doctype html><html lang="es"><meta charset="utf-8"><title>Informe de mejoras · versión 1.2</title><style>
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
<p class="sub">Informe de resultados. Salvo en el apartado de FC 27, son cifras de las {format_price(E["cards"])} cartas con precio de EA FC 24, de junio de 2024.</p>
<div class="tiles">
<div><b>5 rangos</b><span>de precio, en lugar de 3</span></div>
<div><b>{pct(new5["accuracy"])}</b><span>acierta el rango la versión 1.1; la 1.0, el {pct(old3["accuracy"])} con 3</span></div>
<div><b>{pct(new5["within_one"])}</b><span>acierta o se queda en el rango de al lado</span></div>
</div>
<p>El modelo distingue cinco rangos desde la versión 1.1, y acierta {(old3["accuracy"] - new5["accuracy"]) * 100:.0f} puntos menos que antes con tres. A igualdad de rangos la mejora es clara:
adaptado a esos mismos cinco, el modelo anterior acierta el {pct(old5["accuracy"])}. Además estima un precio concreto, con un error
mediano del {pct(X["median_error"], 0)}, y un intervalo.</p>
<p><b><code>sync.bat fc27</code> ya descarga cartas y precios reales de FC 27.</b> La primera prueba gastó una sola petición: 1.000 de las
21.353 cartas con precio, las de mayor valoración. Con esa muestra acierta el {pct(CONTROL["FC 27, las de más valoración"]["accuracy"], 0)}: son las cartas más
difíciles.</p>

<h2>Versión 1.2: el nombre del jugador</h2>
<p>La versión 1.2 tiene en cuenta lo que cuestan las otras cartas del mismo jugador. Todas las de Mbappé, por ejemplo, valen bastante
más de lo que dicen sus atributos. De las cuatro ideas probadas es la única que baja el error: con claridad en FC 27 y
por poco en FC 24.</p>
{ideas}
<p class="note">Cambio del error medio del precio (en escala logarítmica) frente a la versión 1.1, en jugadores con otras cartas a la venta.
Validación cruzada repetida tres veces. Entre paréntesis, intervalo del 95 %: si contiene el cero, puede ser azar.</p>
<ul><li><b>Ritmo:</b> es cierto que un ritmo bajo abarata la carta, pero el modelo ya lo había aprendido del ritmo y la posición.</li>
<li><b>Estilos+:</b> ocurre lo mismo. FC 24 no los distingue en los datos, así que ahí se probó con los estilos normales.</li>
<li><b>Retos (SBC):</b> las de FC 27 sin mercado ya estaban fuera. En FC 24 quitar 140 cartas no cambia nada; se identificaron por el nombre de la edición.</li>
<li><b>Precio cero:</b> nunca han entrado en el entrenamiento, en ninguna versión.</li></ul>
{exam12}
<p>En las cartas apartadas, el error medio baja un 9 % cuando el jugador tiene otras cartas, y apenas cambia cuando no. El acierto de rango cambia tan poco que
puede ser azar. Una carta firmada y su versión normal nunca se usan para predecirse entre sí.</p>

<h2>Primera medida con FC 27</h2>
{control}
<p class="note">Versión 1.2, validación cruzada. FC 27: precios de consola del 23 de diciembre de 2026.</p>
<ul><li><b>La causa es la muestra, no la temporada.</b> Con las cartas más valoradas de FC 24, el modelo acierta menos que con las de FC 27.
Con el mismo número de cartas de FC 24 elegidas al azar, sube al {pct(CONTROL["FC 24, al azar"]["accuracy"], 0)}.</li>
<li><b>La versión 1.1 ya ganaba a la 1.0 en FC 27.</b> En {E27["exam_cards"]} cartas de jugadores apartados acierta el {pct(x27["new"]["5"]["accuracy"], 0)}, y la 1.0 el {pct(x27["v1"]["5"]["accuracy"], 0)}.
Con tan pocas cartas la ventaja es imprecisa: entre {low27} y {high27} puntos, con un 95 % de confianza.</li>
<li><b>Precios falsos eliminados.</b> El servicio da un precio a cartas que no se venden, como iconos «a 750 monedas». Eran 26 de 1.000.
Con ellas, el acierto de la versión 1.1 parecía del 64 % en vez del 57 %, porque formaban un rango facilísimo.</li>
<li><b>Dato nuevo:</b> la carta firmada se trata como un artículo distinto, porque tiene otro precio.</li></ul>
{curve27}
<p>El acierto sigue subiendo con cada carta añadida. Descargar el catálogo completo, unas 22 peticiones, es la mejora más clara que queda.</p>

<h2>De la versión 1.0 a la 1.1: examen final</h2>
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
<h2>Qué pesa en el precio</h2>
{weights}
<p>La edición y la valoración mandan. No aportan nada apreciable: {negligible}. En el caso de la posición, es probable que
los atributos ya la delaten. Estos pesos indican de qué se sirve el modelo, no qué causa el precio.</p>

<h2>Cuántos rangos usar</h2>
{ranges}
<p>Cinco es el equilibrio elegido: con seis o siete el acierto cae más rápido. Se cambia con una línea, <code>price_ranges</code>,
en el fichero de la temporada. Las fronteras se recalculan con el mercado de cada año.</p>

<h2>Dónde sigue fallando</h2>
{confusion}
<p class="note">Versión 1.2, validación cruzada con todas las cartas de FC 24. En número de cartas.</p>
<p>El segundo rango es el más difícil: muchas de sus cartas se confunden con el tercero, el más poblado. Las más caras tienden a
quedarse cortas, probablemente porque influyen la popularidad del jugador y la oferta, que los datos no recogen.</p>

<h2>Algoritmos comparados</h2>
{algorithms}
<p>También probé CatBoost, más variables derivadas y combinaciones de varios modelos. Empataban con el elegido, que es más sencillo y no
añade dependencias.</p>

<h2>Más cartas deberían ayudar</h2>
{curve}
<p>Al dar más cartas al modelo, mejora de forma constante, igual que en FC 27. El catálogo completo de FC 27 es unas siete veces mayor
que este, así que cabe esperar un resultado mejor, pero hay que medirlo.</p>

<h2>Sincronización desde internet</h2>
{sources}
<p>FUT Data es un servicio independiente, no de EA. Una sincronización completa gasta unas 22 peticiones, así que el cupo gratuito da para
unas 45; después cuesta desde 29 dólares al mes. Cada <code>sync.bat</code> trae los últimos precios que tenga el
servicio y reentrena.</p>
<p>El tope de peticiones por sincronización se fija con <code>max_requests</code>. La última descarga queda guardada, y
<code>sync.bat fc27 --offline</code> reentrena con ella sin gastar ninguna. <b>Comprobado con la API real:</b> una petición.
<b>Comprobado solo con un servidor de pruebas:</b> la descarga de varias páginas seguidas.</p>

<h2>Cómo se ha medido</h2>
<ul><li><b>Versiones 1.0 y 1.1:</b> todas las cartas de un jugador caen en el mismo lado, entrenamiento o prueba.</li>
<li><b>Versión 1.2:</b> se imita el uso real. Se predice una carta sin ver su precio, pero sí el de las otras del jugador. Es una situación algo más fácil, así que sus cifras no se
comparan directamente con las anteriores; la tabla de la versión 1.2 mide las dos en las mismas condiciones.</li>
<li>En FC 24, las decisiones de la 1.1 se tomaron con validación cruzada en {format_price(E["dev_cards"])} cartas; el examen usa otras {E["exam_cards"]}.</li>
<li>Con 5 rangos, la versión 1.0 se evalúa con su mismo clasificador, ampliado de tres clases a cinco.</li>
<li>Los ajustes de la versión 1.0 sí se eligieron viendo todas las cartas, lo que en todo caso la favorece en la comparación.</li>
<li>Las cifras se regeneran con <code>scripts/experimentos.py</code> y <code>scripts/hipotesis.py</code>, y este documento con <code>scripts/informe_pdf.py</code>.</li></ul>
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
