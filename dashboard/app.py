import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from airquality import db
from airquality.config import CITIES, TEST_DAYS

WHO_LIMIT = 15
ACTUAL_COLOR = "#898781"
MODEL_COLOR = "#2a78d6"
BASELINE_COLORS = {"model": MODEL_COLOR, "persistence": "#eb6834", "yesterday": "#1baf7a"}

AIR_SQL = """
SELECT city, ts, pm2_5
FROM air_quality
WHERE ts > (SELECT max(ts) FROM air_quality) - interval '7 days'
ORDER BY city, ts
"""

LATEST_FORECAST_SQL = """
SELECT p.city, p.made_at, p.ts, p.pm2_5
FROM predictions p
JOIN (SELECT city, max(made_at) AS made_at FROM predictions GROUP BY city) latest
    USING (city, made_at)
ORDER BY p.city, p.ts
"""

PAST_FORECAST_SQL = """
SELECT p.ts, p.pm2_5 AS forecast, a.pm2_5 AS actual
FROM predictions p
JOIN air_quality a ON a.city = p.city AND a.ts = p.ts
WHERE p.city = :city
    AND p.horizon = :horizon
    AND p.ts > (SELECT max(ts) FROM air_quality) - interval '7 days'
ORDER BY p.ts
"""

RUNS_SQL = """
SELECT version, trained_at, mae, rmse, mae_persistence, mae_yesterday, promoted,
    mae_by_horizon, importance
FROM model_runs
ORDER BY trained_at DESC
"""


@st.cache_resource
def get_engine():
    engine = db.get_engine()
    db.init_db(engine)
    return engine


@st.cache_data(ttl=300)
def query(sql, **params):
    return db.read_sql(get_engine(), sql, **params)


def style(fig, title, height=360):
    fig.update_layout(
        title=title,
        height=height,
        margin=dict(l=0, r=0, t=40, b=0),
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=1, xanchor="right", title=None),
    )
    return fig


def add_who_line(fig, vertical=False):
    line = dict(line_dash="dot", line_color="#d03b3b", annotation_text="WHO 24h guideline")
    if vertical:
        fig.add_vline(x=WHO_LIMIT, annotation_position="top right", **line)
    else:
        fig.add_hline(y=WHO_LIMIT, annotation_position="top left", **line)


def city_series(air, city):
    return air[air["city"] == city].set_index("ts")["pm2_5"]


def show_current(air, cities):
    columns = st.columns(len(cities))
    for column, city in zip(columns, cities):
        series = city_series(air, city)
        now = series.iloc[-1]
        day_ago = series.get(series.index[-1] - pd.Timedelta(hours=24))
        delta = None if day_ago is None else f"{now - day_ago:+.1f} in 24h"
        column.metric(
            city, f"{now:.1f}", delta,
            delta_color="inverse", border=True, chart_data=series.tail(48).tolist(),
        )
    st.caption(
        "Current hourly PM2.5 in µg/m³, change against the same hour yesterday and the last 48 hours. "
        f"The WHO 24-hour guideline is {WHO_LIMIT} µg/m³."
    )


def forecast_peaks(forecast):
    peaks = forecast.groupby("city", as_index=False).agg(peak=("pm2_5", "max"))
    places = [(city, lat, lon) for city, (lat, lon) in CITIES.items()]
    return pd.DataFrame(places, columns=["city", "lat", "lon"]).merge(peaks, on="city")


def peak_colors(peaks):
    return dict(
        color="peak",
        color_continuous_scale=px.colors.sequential.Reds[2:],
        range_color=[0, max(peaks["peak"].max(), 2 * WHO_LIMIT)],
        labels={"peak": "Peak, µg/m³"},
    )


def peak_map(peaks):
    # a plain SVG map: no WebGL and no map tiles needed
    fig = px.scatter_geo(
        peaks, lat="lat", lon="lon", size="peak", text="city", hover_name="city",
        hover_data={"lat": False, "lon": False, "city": False, "peak": ":.1f"},
        size_max=40, **peak_colors(peaks),
    )
    fig.update_traces(textposition="top center")
    fig.update_layout(coloraxis_showscale=False)
    fig.update_geos(
        projection_type="mercator", lonaxis_range=[-11, 31], lataxis_range=[35, 59], resolution=50,
        showland=True, landcolor="rgba(128, 128, 128, 0.15)", showocean=False, showframe=False,
        showcountries=True, countrycolor="rgba(128, 128, 128, 0.5)",
        coastlinecolor="rgba(128, 128, 128, 0.5)", bgcolor="rgba(0, 0, 0, 0)",
    )
    return style(fig, "Forecast peak over the next 24 hours", height=480)


def peak_chart(peaks):
    fig = px.bar(peaks.sort_values("peak"), x="peak", y="city", orientation="h", **peak_colors(peaks))
    add_who_line(fig, vertical=True)
    fig.update_layout(coloraxis_showscale=False, xaxis_title="µg/m³", yaxis_title=None)
    return style(fig, "Peak by city", height=480)


def history_chart(series, forecast):
    fig = go.Figure()
    fig.add_scatter(x=series.index, y=series, name="Actual", line=dict(color=ACTUAL_COLOR))
    if not forecast.empty:
        # start the line at the hour the forecast was made from, which can lag the latest actual
        made_at = forecast["made_at"].iloc[0]
        x = [made_at, *forecast["ts"]]
        y = [series.get(made_at), *forecast["pm2_5"]]
        fig.add_scatter(x=x, y=y, name="Forecast", line=dict(color=MODEL_COLOR, dash="dash"))
    add_who_line(fig)
    fig.update_layout(hovermode="x unified", yaxis_title="µg/m³")
    return style(fig, "Last 7 days and the latest 24h forecast")


def past_forecast_chart(past, horizon):
    fig = go.Figure()
    fig.add_scatter(x=past["ts"], y=past["actual"], name="Actual", line=dict(color=ACTUAL_COLOR))
    fig.add_scatter(x=past["ts"], y=past["forecast"], name="Forecast", line=dict(color=MODEL_COLOR))
    fig.update_layout(hovermode="x unified", yaxis_title="µg/m³")
    return style(fig, f"Forecasts made {horizon}h ahead vs actual")


def show_city(air, forecast, city):
    series = city_series(air, city)
    left, right = st.columns(2)
    left.plotly_chart(history_chart(series, forecast[forecast["city"] == city]))
    with right:
        horizon = st.slider("Forecast horizon, hours ahead", 1, 24, 24)
        past = query(PAST_FORECAST_SQL, city=city, horizon=horizon)
        if past.empty:
            st.info("No past forecasts to check yet.")
            return
        st.plotly_chart(past_forecast_chart(past, horizon))
        past["persistence"] = past["ts"].map(series.shift(horizon, freq="h"))
        scored = past.dropna()
        model_mae = (scored["forecast"] - scored["actual"]).abs().mean()
        persistence_mae = (scored["persistence"] - scored["actual"]).abs().mean()
        st.caption(
            f"Realized MAE over the last {len(scored)} hours: **{model_mae:.2f} µg/m³** "
            f"(persistence baseline: {persistence_mae:.2f} µg/m³)."
        )


def horizon_chart(mae_by_horizon):
    df = pd.DataFrame(mae_by_horizon)
    df.index = df.index + 1
    fig = px.line(df, color_discrete_map=BASELINE_COLORS)
    fig.update_layout(hovermode="x unified", xaxis_title="hours ahead", yaxis_title="MAE, µg/m³")
    return style(fig, "Test MAE by horizon", height=400)


def importance_chart(importance):
    top = pd.Series(importance).head(15).sort_values()
    fig = px.bar(x=top.values, y=top.index, orientation="h", color_discrete_sequence=[MODEL_COLOR])
    fig.update_layout(xaxis_title="permutation importance", yaxis_title=None)
    return style(fig, "Feature importance", height=400)


def show_model(runs):
    if runs.empty:
        st.info("No model runs yet. The first model is trained during bootstrap.")
        return
    st.dataframe(
        runs.drop(columns=["mae_by_horizon", "importance"]),
        hide_index=True,
        column_config={
            "trained_at": st.column_config.DatetimeColumn("trained at, UTC", format="YYYY-MM-DD HH:mm"),
            "mae": st.column_config.NumberColumn("MAE", format="%.2f"),
            "rmse": st.column_config.NumberColumn("RMSE", format="%.2f"),
            "mae_persistence": st.column_config.NumberColumn("MAE persistence", format="%.2f"),
            "mae_yesterday": st.column_config.NumberColumn("MAE same hour yesterday", format="%.2f"),
        },
    )
    latest = runs.iloc[0]
    st.caption(
        f"Errors in µg/m³ on the last {TEST_DAYS} days. "
        "A new model is promoted only if it beats persistence. "
        f"Charts below are for the latest run, {latest['version']}."
    )
    left, right = st.columns(2)
    left.plotly_chart(horizon_chart(json.loads(latest["mae_by_horizon"])))
    right.plotly_chart(importance_chart(json.loads(latest["importance"])))


st.set_page_config(page_title="PM2.5 forecast", layout="wide")
st.title("PM2.5 forecast for European cities")

air = query(AIR_SQL)
if air.empty:
    query.clear()
    st.info("Waiting for the first data load (bootstrap). Refresh the page in a minute or two.")
    st.stop()

forecast = query(LATEST_FORECAST_SQL)
runs = query(RUNS_SQL)

st.caption(
    "Hourly data from Open-Meteo (CAMS air-quality model). Airflow loads new data and writes "
    "a 24h forecast every hour and retrains the model daily. "
    f"Latest data: {air['ts'].max():%Y-%m-%d %H:%M} UTC."
)

cities = [city for city in CITIES if city in set(air["city"])]
show_current(air, cities)
if forecast.empty:
    st.info("No forecasts yet. The map appears after the first prediction run.")
else:
    peaks = forecast_peaks(forecast)
    left, right = st.columns([3, 2])
    left.plotly_chart(peak_map(peaks), config={"scrollZoom": False})
    right.plotly_chart(peak_chart(peaks))

st.header("City")
city = st.selectbox("City", cities, label_visibility="collapsed", width=300)
show_city(air, forecast, city)

st.header("Model")
show_model(runs)

# don't keep half-empty results cached while bootstrap is still running
if forecast.empty or runs.empty:
    query.clear()
