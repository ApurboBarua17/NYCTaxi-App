"""NYC Yellow Taxi fare estimator (MIS 545, Team: The Office).

Run:  streamlit run app.py
First time only:  python train_model.py   (creates models/xgb_pretrip.json)
"""
import datetime as dt
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import xgboost as xgb

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "xgb_pretrip.json"
METRICS_PATH = ROOT / "models" / "metrics.json"
ZONES_PATH = ROOT / "data" / "taxi_zones.csv"
CATS_PATH = ROOT / "models" / "categories.json"

FEATURES = ["PULocationID", "DOLocationID", "pickup_hour", "pickup_dayofweek", "is_weekend"]
FEATURE_LABELS = ["Pickup zone", "Drop-off zone", "Time of day", "Day of week", "Weekend"]

# Palette from the team deck
BLUE, NAVY, CREAM = "#1800AD", "#192B82", "#F8F1EC"
LIGHT_BLUE, YELLOW, PINK, INK, GREY = "#C6E6FF", "#FEC901", "#F2005D", "#1B1B1B", "#656565"

EXAMPLES = {
    "Times Sq to JFK": (230, 132),
    "Times Sq to Newark": (230, 1),
    "Times Sq to Central Park": (230, 43),
    "FiDi to Upper East Side": (88, 237),
}

st.set_page_config(page_title="NYC Taxi Fare Estimator", page_icon="🚕", layout="centered")

st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
html, body, [class*="css"], .stApp {{ font-family: 'Inter', sans-serif; }}
#MainMenu, footer, header[data-testid="stHeader"] {{ visibility: hidden; height: 0; }}
.block-container {{ padding-top: 2.2rem; max-width: 880px; }}
.eyebrow {{ font-size: .78rem; color: {GREY}; letter-spacing: .04em; margin-bottom: .2rem; }}
.title {{ font-weight: 800; font-size: 2.3rem; line-height: 1.05; color: {BLUE};
         text-transform: uppercase; margin: 0 0 .6rem 0; }}
.lede {{ font-size: 1.02rem; color: {INK}; max-width: 38rem; margin-bottom: 1.6rem; }}
.h2 {{ font-weight: 800; font-size: 1.05rem; color: {BLUE}; text-transform: uppercase;
       letter-spacing: .02em; margin: 2.2rem 0 .2rem 0; }}
.cap {{ font-size: .88rem; color: {GREY}; margin-bottom: .4rem; }}
.result {{ background: {BLUE}; border-radius: 14px; padding: 1.5rem 1.6rem; color: white; }}
.result .lab {{ font-size: .72rem; letter-spacing: .12em; color: {YELLOW}; text-transform: uppercase; }}
.result .big {{ font-size: 3.6rem; font-weight: 800; color: {YELLOW}; line-height: 1.1; }}
.result .sub {{ font-size: .88rem; color: #D6D2FF; margin-top: .3rem; }}
.stepnum {{ color: {YELLOW}; font-weight: 800; font-size: 1.1rem; }}
.step b {{ color: {BLUE}; text-transform: uppercase; font-size: .85rem; letter-spacing: .02em; }}
.step p {{ font-size: .9rem; margin: .15rem 0 0 0; }}
.note {{ background: {LIGHT_BLUE}; border-radius: 10px; padding: .9rem 1.1rem; font-size: .9rem; }}
.stat {{ background: white; border-radius: 10px; padding: .8rem 1rem; }}
.stat .n {{ font-size: 1.5rem; font-weight: 800; color: {BLUE}; }}
.stat .l {{ font-size: .78rem; color: {GREY}; }}
.st-key-trip {{ background: white; border-radius: 14px; border: none !important; padding: 1.1rem 1.2rem; }}
.stButton button {{ border-radius: 999px; border: 1px solid {BLUE}; color: {BLUE}; background: transparent;
                    font-size: .8rem; padding: .15rem .8rem; }}
.stButton button:hover {{ background: {BLUE}; color: white; border-color: {BLUE}; }}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------- data
@st.cache_data
def load_zones():
    z = pd.read_csv(ZONES_PATH)
    z = z[~z["Zone"].eq("Unknown")].copy()
    label = z["Zone"] + "  ·  " + z["Borough"]
    dup = label.duplicated(keep=False)
    z["label"] = label.where(~dup, label + "  #" + z["LocationID"].astype(str))
    z = z.sort_values("label").reset_index(drop=True)
    return z


@st.cache_resource
def load_model():
    model = xgb.XGBRegressor(enable_categorical=True)
    model.load_model(MODEL_PATH)
    return model


@st.cache_data
def load_metrics():
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text())
    return {}


@st.cache_data
def load_categories():
    """Zone IDs the model saw in training (pickup and drop-off lists differ slightly)."""
    c = json.loads(CATS_PATH.read_text())
    return {k: pd.Index(v, dtype="int16") for k, v in c.items()}


def make_frame(pu, do, hours, dow):
    hours = list(hours)
    cats = load_categories()
    return pd.DataFrame({
        "PULocationID": pd.Categorical([pu] * len(hours), categories=cats["PULocationID"]),
        "DOLocationID": pd.Categorical([do] * len(hours), categories=cats["DOLocationID"]),
        "pickup_hour": pd.array(hours, dtype="int8"),
        "pickup_dayofweek": pd.array([dow] * len(hours), dtype="int8"),
        "is_weekend": pd.array([int(dow >= 5)] * len(hours), dtype="int8"),
    })[FEATURES]


def style(fig, height):
    fig.update_layout(
        height=height, margin=dict(l=0, r=0, t=10, b=0), paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Inter, sans-serif", color=INK, size=12),
        showlegend=False,
    )
    return fig


# ---------------------------------------------------------------------------- header
st.markdown('<div class="eyebrow">MIS 545 · TEAM THE OFFICE</div>', unsafe_allow_html=True)
st.markdown('<div class="title">NYC taxi fare<br>estimator</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="lede">Pick where you start, where you are going and when. '
    "A machine learning model trained on millions of real May 2026 yellow taxi trips "
    "estimates the metered fare <b>before the ride starts</b>.</div>",
    unsafe_allow_html=True,
)

if not (MODEL_PATH.exists() and CATS_PATH.exists()):
    st.error("The trained model file is missing. In a terminal, in this folder, run: "
             "`python train_model.py` (takes 10 to 20 minutes), then refresh this page.")
    st.stop()

zones = load_zones()
label_of = dict(zip(zones["LocationID"], zones["label"]))
id_of = {v: k for k, v in label_of.items()}
cats = load_categories()
pu_labels = zones.loc[zones["LocationID"].isin(cats["PULocationID"]), "label"].tolist()
do_labels = zones.loc[zones["LocationID"].isin(cats["DOLocationID"]), "label"].tolist()
model = load_model()
metrics = load_metrics()
mae = metrics.get("test_mae", 4.29)

# ---------------------------------------------------------------------------- inputs
st.session_state.setdefault("pu", label_of[230])
st.session_state.setdefault("do", label_of[132])


def pick(pu_id, do_id):
    st.session_state["pu"], st.session_state["do"] = label_of[pu_id], label_of[do_id]


left, right = st.columns([1.05, 1], gap="large")

with left:
    with st.container(border=True, key="trip"):
        st.markdown('<div class="h2" style="margin-top:.2rem">Your trip</div>', unsafe_allow_html=True)
        pu_label = st.selectbox("Pickup zone", pu_labels, key="pu")
        do_label = st.selectbox("Drop-off zone", do_labels, key="do")
        c1, c2 = st.columns(2)
        day = c1.date_input("Date", value=dt.date(2026, 5, 20))
        time = c2.time_input("Time", value=dt.time(14, 0), step=3600)
        st.markdown('<div class="cap" style="margin-top:.4rem">Try an example</div>', unsafe_allow_html=True)
        ex_cols = st.columns(2)
        for i, (name, (a, b)) in enumerate(EXAMPLES.items()):
            ex_cols[i % 2].button(name, key=f"ex_{name}", on_click=pick, args=(a, b))

pu, do = id_of[pu_label], id_of[do_label]
hour, dow = time.hour, day.weekday()
frame = make_frame(pu, do, [hour], dow)
fare = float(model.predict(frame)[0])

with right:
    st.markdown(
        f"""<div class="result">
        <div class="lab">Estimated fare</div>
        <div class="big">${max(fare, 0):,.2f}</div>
        <div class="sub">Metered fare only. On average the model is off by about
        <b>${mae:.2f}</b>, so expect roughly ${max(fare - mae, 0):,.0f} to ${fare + mae:,.0f}.</div>
        </div>""",
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="cap" style="margin-top:.7rem">{day.strftime("%A, %B %d")} at '
        f'{time.strftime("%I:%M %p").lstrip("0")}</div>',
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------- hour chart
st.markdown('<div class="h2">Does the time of day matter?</div>', unsafe_allow_html=True)
st.markdown('<div class="cap">Estimated fare for this same trip at every hour of the day.</div>',
            unsafe_allow_html=True)
hours = list(range(24))
by_hour = model.predict(make_frame(pu, do, hours, dow))
fig = go.Figure(go.Bar(
    x=hours, y=by_hour,
    marker_color=[YELLOW if h == hour else BLUE for h in hours],
    hovertemplate="%{x}:00 → $%{y:.2f}<extra></extra>",
))
fig.update_xaxes(tickmode="array", tickvals=[0, 3, 6, 9, 12, 15, 18, 21],
                 ticktext=["12am", "3am", "6am", "9am", "12pm", "3pm", "6pm", "9pm"],
                 showgrid=False, zeroline=False)
fig.update_yaxes(tickprefix="$", gridcolor="#E7DFD8", zeroline=False)
fig.update_yaxes(range=[0, max(by_hour) * 1.1])
st.plotly_chart(style(fig, 260), width="stretch", config={"displayModeBar": False})

# ---------------------------------------------------------------------------- why this price
st.markdown('<div class="h2">Why this price?</div>', unsafe_allow_html=True)
contribs = model.get_booster().predict(
    xgb.DMatrix(frame, enable_categorical=True), pred_contribs=True)[0]
base, parts = float(contribs[-1]), contribs[:-1]
st.markdown(
    f'<div class="cap">Start from the average fare (${base:,.2f}). Pink bars push this trip\'s '
    "estimate up, blue bars push it down. This is the same SHAP method from our slides, "
    "applied to your trip.</div>",
    unsafe_allow_html=True,
)
order = sorted(range(len(parts)), key=lambda i: abs(parts[i]))
fig2 = go.Figure(go.Bar(
    y=[FEATURE_LABELS[i] for i in order], x=[float(parts[i]) for i in order], orientation="h",
    marker_color=[PINK if parts[i] >= 0 else BLUE for i in order],
    text=[f"{parts[i]:+.2f}" for i in order], textposition="outside", cliponaxis=False,
    hovertemplate="%{y}: %{x:+.2f} dollars<extra></extra>",
))
lo, hi = min(min(parts), 0), max(max(parts), 0)
pad = (hi - lo) * 0.18 + 0.5
fig2.update_xaxes(range=[lo - (pad if lo < 0 else 0.3), hi + pad], tickformat="$,.0f", gridcolor="#E7DFD8", zeroline=True,
                  zerolinecolor=INK, zerolinewidth=1)
fig2.update_yaxes(showgrid=False)
st.plotly_chart(style(fig2, 250), width="stretch", config={"displayModeBar": False})

# ---------------------------------------------------------------------------- explainer
st.markdown('<div class="h2">How it works</div>', unsafe_allow_html=True)
s1, s2, s3 = st.columns(3, gap="medium")
for col, num, head, body in [
    (s1, "01", "Learn", "The model studied about 2.7 million May 2026 yellow taxi trips and the fares riders paid."),
    (s2, "02", "Use what you know now", "Only things known before the ride: pickup zone, drop-off zone, hour and day."),
    (s3, "03", "Estimate", "XGBoost combines hundreds of small decision trees to estimate the fare."),
]:
    col.markdown(f'<div class="step"><span class="stepnum">{num}</span><br><b>{head}</b><p>{body}</p></div>',
                 unsafe_allow_html=True)

st.markdown('<div class="h2">What to keep in mind</div>', unsafe_allow_html=True)
st.markdown(
    """<div class="note">
    This estimates the <b>metered fare</b> only. Tolls, tips, surcharges, traffic, route and
    surge conditions are not included, because they are not known before the ride.
    The model learned from May 2026 only, so other seasons may differ. Zone numbers are labels,
    not distances.</div>""",
    unsafe_allow_html=True,
)

if metrics:
    st.markdown('<div class="h2">Model scorecard</div>', unsafe_allow_html=True)
    note = " (quick test run, not the full model)" if metrics.get("quick_sample") else ""
    st.markdown(f'<div class="cap">Measured on trips the model had never seen{note}.</div>',
                unsafe_allow_html=True)
    k1, k2, k3, k4 = st.columns(4)
    for col, n, l in [
        (k1, f"${metrics['test_mae']:.2f}", "average error (MAE)"),
        (k2, f"${metrics['test_rmse']:.2f}", "RMSE"),
        (k3, f"{metrics['test_r2']:.3f}", "R-squared"),
        (k4, f"{metrics['trips_test']:,}", "test trips"),
    ]:
        col.markdown(f'<div class="stat"><div class="n">{n}</div><div class="l">{l}</div></div>',
                     unsafe_allow_html=True)
