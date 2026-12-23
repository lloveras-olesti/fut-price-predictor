"""Interfaz local. Ábrela con app.bat o con: streamlit run app.py"""

import pandas as pd
import streamlit as st

from futprice.clean import DETAIL_STATS, FACE_STATS
from futprice.config import POSITIONS, SeasonError, list_seasons, load_season
from futprice.predict import (
    band_labels,
    format_estimate,
    format_price,
    load_model,
    load_results,
    probabilities,
)
from futprice.train import predict_cards, to_band

st.set_page_config(page_title="Predictor de precios FUT", page_icon="⚽", layout="centered")


@st.cache_data
def cached_results(season_id: str, stamp: float):
    return load_results(load_season(season_id))


@st.cache_resource
def cached_model(season_id: str, stamp: float):
    return load_model(load_season(season_id))


def show_prediction(row: pd.Series, cuts: list[int]) -> int:
    labels, probs = band_labels(cuts), probabilities(row, cuts)
    best = int(probs.argmax())
    left, right = st.columns(2)
    left.metric("Rango de precio previsto (monedas)", labels[best])
    right.metric("Precio estimado", format_estimate(row["Estimate"]))
    right.caption(f"8 de cada 10 veces, entre {format_estimate(row['Low'])} y {format_estimate(row['High'])}")
    if int(to_band(row["Estimate"], cuts)) != best:
        st.caption("El precio estimado cae fuera del rango más probable: la carta está entre dos rangos.")
    for label, p in zip(labels, probs, strict=True):
        st.progress(float(min(max(p, 0), 1)), text=f"{label} · {p:.0%}")
    return best


def pick_card(cards: pd.DataFrame, key: str) -> pd.Series:
    left, right = st.columns(2)
    name = left.selectbox("Jugador", sorted(cards["Name"].unique()), key=f"{key}_name")
    options = cards[cards["Name"] == name].sort_values("Rating", ascending=False)

    def label(i) -> str:
        row = options.loc[i]
        text = f"{row['Release']} · {row['Rating']:.0f}"
        text += {"pristine": " · firmada", "holographic": " · holográfica"}.get(row.get("Hologram"), "")
        kind = [c for c in ("Release", "Rating", "Hologram") if c in options]
        same = (options[kind].astype(str) == row[kind].astype(str)).all(axis=1)
        if same.sum() > 1:
            text += f" · {row.get('Club', '')} · n.º {list(options.index[same]).index(i) + 1}"
        return text

    chosen = right.selectbox(
        "Edición de la carta", options.index, format_func=label, key=f"{key}_card_{name}"
    )
    return cards.loc[chosen]


def tab_card(cards: pd.DataFrame, cuts: list[int]) -> None:
    card = pick_card(cards, "card")
    details = [", ".join(card["Pos"]), *(card.get(c) for c in ("Club", "League", "Nation"))]
    st.caption(" · ".join(str(d) for d in details if pd.notna(d)))
    names = ["Ritmo", "Tiro", "Pase", "Regate", "Defensa", "Físico"]
    if "GK" in card["Pos"]:
        names = ["Estirada", "Paradas", "Saque", "Reflejos", "Velocidad", "Colocación"]
    stats = [(n, card[s]) for n, s in zip(names, FACE_STATS, strict=True) if s in card and pd.notna(card[s])]
    if stats:
        for column, (n, value) in zip(st.columns(len(stats)), stats, strict=True):
            column.metric(n, f"{value:.0f}")
    st.divider()
    best = show_prediction(card, cuts)
    if pd.notna(card["Price"]):
        off = abs(int(to_band(card["Price"], cuts)) - best)
        verdict = {0: "✅ acierta el rango", 1: "🟡 se queda en el rango de al lado"}.get(off, "❌ falla el rango")
        st.write(f"Precio en los datos: **{format_price(card['Price'])}** · {verdict}")
        st.caption("Predicción hecha por un modelo que no ha visto el precio de esta carta, solo los de otras.")
    else:
        st.write("Esta carta no tiene precio de mercado en los datos: el modelo estima el que tendría.")


def tab_simulate(cards: pd.DataFrame, season, stamp: float) -> None:
    st.write("Parte de una carta existente y cambia lo que quieras para estimar una carta que aún no ha salido.")
    base = pick_card(cards, "sim")
    key = f"sim_{season.id}_{base['CardId']}"
    left, right = st.columns(2)
    releases = sorted(cards["Release"].unique())
    release = left.selectbox("Versión", releases, releases.index(base["Release"]), key=f"{key}_release")
    positions = right.multiselect("Posiciones", POSITIONS, base["Pos"], key=f"{key}_pos")
    result = st.container()
    names = [c for c in ["Rating", "Skills", "WeakFoot", *FACE_STATS, *DETAIL_STATS] if pd.notna(base.get(c))]
    table = pd.DataFrame({"Atributo": names, "Valor": [int(base[c]) for c in names]})
    edited = st.data_editor(
        table,
        hide_index=True,
        disabled=["Atributo"],
        column_config={"Valor": st.column_config.NumberColumn(min_value=1, max_value=99, required=True)},
        key=f"{key}_table",
    )
    if not positions:
        result.info("Elige al menos una posición.")
        return
    card = base.to_dict() | dict(zip(edited["Atributo"], edited["Valor"], strict=True))
    card |= {"Release": release, "Pos": positions}
    if release != base["Release"] and "Group" in cards:
        card["Group"] = cards.loc[cards["Release"] == release, "Group"].mode().iloc[0]
    columns = [c for c in cards if c not in ("Estimate", "Low", "High") and not c.startswith("p_")]
    bundle = cached_model(season.id, stamp)
    with result:
        show_prediction(predict_cards(pd.DataFrame([card])[columns], bundle).iloc[0], bundle["cuts"])
        st.caption("Cuenta el precio de las otras cartas del jugador. Sin cambios, tenderá a repetir el precio real.")


def tab_quality(metrics: dict) -> None:
    o = metrics["overall"]
    first, second, third = st.columns(3)
    first.metric("Acierta el rango", f"{o['accuracy']:.1%}")
    first.caption(f"Decir siempre el más frecuente: {o['baseline_accuracy']:.1%}")
    second.metric("Acierta o queda al lado", f"{o['within_one']:.1%}")
    third.metric("Error mediano de precio", f"{metrics['median_error']:.0%}")
    if metrics["sure_accuracy"] is not None:
        st.write(
            f"Cuando da a un rango un 70 % o más ({metrics['sure_share']:.0%} de las cartas), "
            f"acierta el **{metrics['sure_accuracy']:.0%}**."
        )
    st.caption(
        f"{metrics['cards_with_price']} cartas con precio, cada una predicha sin haber visto el suyo. "
        f"Entrenado el {metrics['trained_at'][:16].replace('T', ' a las ')}."
    )
    if len(metrics["by_player"]) == 2:
        k, n = metrics["by_player"]["known"], metrics["by_player"]["new"]
        st.write(
            f"Con otras cartas del jugador a la venta acierta el **{k['accuracy']:.0%}** ({k['cards']} cartas); "
            f"si es su única carta, el **{n['accuracy']:.0%}** ({n['cards']})."
        )
    labels = band_labels(metrics["cuts"])
    st.subheader("Real (filas) frente a previsto (columnas)")
    st.dataframe(pd.DataFrame(metrics["confusion"], index=labels, columns=labels), width="stretch")
    st.subheader("Qué pesa en el precio")
    st.caption("Cuánto crece el error del modelo si se baraja cada grupo de variables entre cartas.")
    weights = pd.Series(metrics["weights"], name="Aumento del error").to_frame()
    st.dataframe(weights.style.format("{:+.0%}"), width="stretch")
    st.subheader("Por posición")
    table = pd.DataFrame(metrics["positions"]).T[["cards", "accuracy", "within_one", "baseline_accuracy"]]
    table.columns = ["Cartas", "Acierto", "Acierto o al lado", "Referencia"]
    formats = {"Cartas": "{:.0f}", "Acierto": "{:.1%}", "Acierto o al lado": "{:.1%}", "Referencia": "{:.1%}"}
    st.dataframe(table.style.format(formats), width="stretch")


def main() -> None:
    st.title("⚽ Predictor de precios FUT")
    ready = [s for s in list_seasons() if (load_season(s).model_dir / "metrics.json").exists()]
    if not ready:
        st.warning("Todavía no hay ninguna temporada sincronizada. Ejecuta `sync.bat demo` para probarlo.")
        return
    ready.sort(key=lambda s: (s != "demo", s), reverse=True)  # la más reciente primero, la demo al final
    chosen = st.selectbox("Temporada", ready, format_func=lambda s: load_season(s).name)
    season = load_season(chosen)
    stamp = (season.model_dir / "metrics.json").stat().st_mtime
    cards, metrics = cached_results(chosen, stamp)
    if "PriceAt" in cards and cards["PriceAt"].notna().any():
        latest = pd.to_datetime(cards["PriceAt"], utc=True, format="ISO8601").max()
        st.caption(f"Precios de consola hasta el {latest:%d/%m/%Y a las %H:%M} UTC, de FUT Data.")
    card, simulate, quality = st.tabs(["Consultar carta", "Simular carta", "Calidad del modelo"])
    with card:
        tab_card(cards, metrics["cuts"])
    with simulate:
        tab_simulate(cards, season, stamp)
    with quality:
        tab_quality(metrics)


try:
    main()
except SeasonError as error:
    st.error(str(error))
