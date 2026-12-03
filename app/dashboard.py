"""Engine condition monitoring and live sensor simulation dashboard."""
import time
import pandas as pd
import requests
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from app.api_client import get_health, get_prediction
from app.simulation import (
    initialize_simulation,
    reset_simulation,
    start_simulation,
    pause_simulation,
    next_cycle,
    record_prediction,
)
from deployment.settings import DATA
from src.data import load_cmapss

st.set_page_config(
    page_title="Engine Monitor",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Compact dashboard layout
st.markdown(
    """
    <style>
        .block-container {
            max-width: 1200px;
            padding-top: 1.5rem;
            padding-bottom: 1.5rem;
            padding-left: 2rem;
            padding-right: 2rem;
        }
        [data-testid="stSidebarContent"] {
            padding-top: 0.75rem;
        }
        [data-testid="stSidebar"] .block-container {
            padding-top: 1rem;
        }
        [data-testid="stVerticalBlock"] {
            gap: 0.75rem;
        }
        h1 {
            font-size: 2rem !important;
            padding-top: 0.25rem !important;
            padding-bottom: 0.25rem !important;
        }
        h2 {
            font-size: 1.4rem !important;
        }
        h3 {
            font-size: 1.15rem !important;
        }
        hr {
            margin-top: 0.5rem !important;
            margin-bottom: 0.5rem !important;
        }
    </style>
    """,
    unsafe_allow_html=True
)

@st.cache_data
def load_test_data():
    """Load and cache the recorded FD001 sensor measurements."""
    return load_cmapss(
        DATA / "raw" / "test_FD001.txt"
    )

def sensor_chart(history, sensor):
    """Create a time-series chart for an individual sensor."""
    figure = px.line(
        history,
        x="cycle",
        y=sensor,
        markers=len(history) == 1,
        labels={
            "cycle": "Operating cycle",
            sensor: "Reading"
        }
    )

    figure.update_traces(
        line=dict(color="#356B78", width=1.8),
        marker=dict(size=5)
    )

    figure.update_layout(
        height=210,
        margin=dict(l=10, r=10, t=10, b=10),
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )

    figure.update_xaxes(showgrid=False)

    figure.update_yaxes(
        gridcolor="#DEE4E2",
        zeroline=False,
        tickformat=".5~g"
    )

    return figure

def gauge_chart(value, maximum, suffix, steps,bar_color, threshold=None):
    """Create a semicircular engine condition indicator."""
    gauge = {
        "axis": {
            "range": [0, maximum],
            "tickwidth": 1,
            "tickcolor": "#657573",
            "tickfont": {"size": 11},
            "ticksuffix": "%" if suffix == "%" else "",
            "nticks": 5
        },
        "bar": {
            "color": bar_color,
            "thickness": 0.65
        },
        "bgcolor": "#EBEFEE",
        "borderwidth": 0,
        "steps": steps
    }

    # Display the classification threshold when applicable
    if threshold is not None:
        gauge["threshold"] = {
            "line": {
                "color": "#B54747",
                "width": 3
            },
            "thickness": 0.9,
            "value": threshold
        }

    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value,
            number={
                "suffix": suffix,
                "valueformat": ".1f",
                "font": {
                    "size": 26,
                    "color": "#263238"
                }
            },
            gauge=gauge
        )
    )

    figure.update_layout(
        height=170,
        margin=dict(l=25, r=25, t=15, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#263238")
    )

    return figure

def prediction_history_chart(records, threshold):
    """Plot recorded failure probabilities and the decision threshold."""
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=records["current_cycle"],
            y=records["failure_probability"] * 100,
            mode="lines+markers",
            name="Failure risk",
            line=dict(color="#356B78", width=2),
            marker=dict(size=4)
        )
    )

    # Highlight predictions that trigger maintenance alerts
    alerts = records.loc[records["maintenance_alert"]]
    if not alerts.empty:
        figure.add_trace(
            go.Scatter(
                x=alerts["current_cycle"],
                y=alerts["failure_probability"] * 100,
                mode="markers",
                name="Maintenance alert",
                marker=dict(color="#B54747", size=7)
            )
        )

    # Show the actual classifier decision threshold
    figure.add_hline(
        y=threshold * 100,
        line_dash="dash",
        line_color="#B54747",
        annotation_text=f"Threshold: {threshold:.0%}",
        annotation_position="top left"
    )

    figure.update_layout(
        height=280,
        margin=dict(l=10, r=10, t=25, b=10),
        xaxis_title="Operating cycle",
        yaxis_title="Failure risk (%)",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(
            orientation="h",
            y=1.15
        )
    )

    figure.update_yaxes(
        range=[0, 100],
        gridcolor="#DEE4E2",
        zeroline=False
    )

    figure.update_xaxes(showgrid=False)
    return figure


# Load the simulation dataset
try:
    data = load_test_data()

except Exception as error:
    st.error(f"Unable to load sensor data: {error}")
    st.stop()


# Check the availability of the prediction service
try:
    health = get_health()

except requests.RequestException:
    pause_simulation()

    st.error(
        "Prediction API unavailable. "
        "Ensure that FastAPI and MLflow are running."
    )

    st.stop()

# Sidebar: engine and simulation controls
with st.sidebar:
    st.title("Engine Monitor")
    st.caption("FD001 / Operations")
    st.divider()
    st.subheader("Monitoring")

    engine_ids = sorted(data["unit"].unique())
    engine_id = st.selectbox(
        "Engine",
        engine_ids,
        format_func=lambda value: f"Engine {value:03d}"
    )
    engine_data = data.loc[
        data["unit"] == engine_id
    ].sort_values("cycle").reset_index(drop=True)

    max_cycle = int(engine_data["cycle"].max())

    # Maintain independent replay state for the selected engine
    initialize_simulation(
        int(engine_id),
        health["model_version"]
    )

    state = st.session_state

    # Synchronize the slider with the simulation controller
    state.cycle_slider = state.current_cycle

    st.slider(
        "Operating cycle",
        min_value=1,
        max_value=max_cycle,
        key="cycle_slider",
        disabled=state.playing,
        on_change=lambda: state.update(
            current_cycle=state.cycle_slider
        )
    )

    current_cycle = state.current_cycle

    st.caption(
        f"Recorded history: {current_cycle} / {max_cycle} cycles"
    )

    st.progress(current_cycle / max_cycle)

    st.divider()

    # Automatic and manual playback controls
    st.subheader("Sensor replay")

    first_col, second_col = st.columns(2)

    start_label = "Start" if current_cycle == 1 else "Resume"

    first_col.button(
        start_label,
        type="primary",
        width="stretch",
        on_click=start_simulation,
        disabled=state.playing or current_cycle >= max_cycle
    )

    second_col.button(
        "Pause",
        width="stretch",
        on_click=pause_simulation,
        disabled=not state.playing
    )

    third_col, fourth_col = st.columns(2)

    third_col.button(
        "Next cycle",
        width="stretch",
        on_click=next_cycle,
        args=(max_cycle,),
        disabled=state.playing or current_cycle >= max_cycle
    )

    fourth_col.button(
        "Reset",
        width="stretch",
        on_click=reset_simulation
    )

    playback_speed = st.selectbox(
        "Playback speed",
        options=[0.5, 1.0, 2.0],
        index=1,
        format_func=lambda speed: {
            0.5: "Slow — 1 cycle / 2 sec",
            1.0: "Normal — 1 cycle / sec",
            2.0: "Fast — 2 cycles / sec"
        }[speed]
    )

    if current_cycle >= max_cycle:

        st.caption("End of recorded sensor history")

    elif state.playing:

        st.markdown(":green[● Simulation running]")

    else:

        st.caption(f"Paused at cycle {current_cycle}")

    st.divider()

    # Connection and deployed model details
    st.subheader("Connection")

    st.markdown(":green[● API connected]")

    st.markdown(
        f"**Classifier:** {health['model_name']}"
    )

    st.markdown(
        f"**Version:** {health['model_version']}"
    )

    st.markdown(
        f"**Horizon:** {health['failure_horizon']} cycles"
    )

    st.divider()

    st.caption(
        "Historical sensor simulation\n\n"
        "NASA C-MAPSS · FD001"
    )

# Use only the readings available up to the current cycle
history = engine_data.loc[
    engine_data["cycle"] <= current_cycle
].copy()

# Main page heading
st.caption("PREDICTIVE MAINTENANCE / FD001")

heading, mode = st.columns([5, 1])

with heading:

    st.title(f"Engine {engine_id:03d}")

    st.caption(
        f"Condition overview · Operating cycle {current_cycle}"
    )

with mode:
    st.caption("SIMULATION MODE")

# Request a new prediction only for an unprocessed cycle
try:
    if current_cycle not in state.predictions:
        prediction = get_prediction(history)
        record_prediction(prediction)
    else:
        prediction = state.predictions[current_cycle]

except requests.RequestException:
    pause_simulation()
    st.error(
        "Unable to retrieve a prediction. "
        "Playback has been paused."
    )
    st.stop()

except OSError:
    pause_simulation()
    st.error(
        "Unable to save the simulation prediction log."
    )
    st.stop()


# Engine condition indicators
st.divider()

failure_risk = prediction["failure_probability"] * 100
threshold_percent = prediction["threshold"] * 100
estimated_rul = prediction["estimated_rul"]

if prediction["maintenance_alert"]:
    risk_color = "#B54747"
else:
    risk_color = "#356B78"

# Failure risk ranges follow the configured classifier threshold
risk_steps = [
    {
        "range": [0, threshold_percent],
        "color": "#D7E8D9"
    },
    {
        "range": [threshold_percent, 100],
        "color": "#F1DDDD"
    }
]

# Visualization ranges for estimated remaining useful life
rul_steps = [
    {
        "range": [0, 30],
        "color": "#F1DDDD"
    },
    {
        "range": [30, 60],
        "color": "#F2E8CE"
    },
    {
        "range": [60, 125],
        "color": "#D7E8D9"
    }
]

# Display the two engine condition gauges
risk_col, rul_col = st.columns(2)
with risk_col:
    with st.container(border=True):
        st.markdown("**Failure risk**")
        risk_figure = gauge_chart(
            value=failure_risk,
            maximum=100,
            suffix="%",
            steps=risk_steps,
            bar_color=risk_color,
            threshold=threshold_percent
        )
        st.plotly_chart(
            risk_figure,
            width="stretch",
            config={"displayModeBar": False},
            key="failure_risk_gauge"
        )
        st.caption(
            f"Decision threshold: {threshold_percent:.0f}%"
        )

with rul_col:
    with st.container(border=True):
        st.markdown("**Estimated remaining useful life**")
        rul_figure = gauge_chart(
            value=estimated_rul,
            maximum=125,
            suffix=" cycles",
            steps=rul_steps,
            bar_color="#356B78"
        )
        st.plotly_chart(
            rul_figure,
            width="stretch",
            config={"displayModeBar": False},
            key="rul_gauge"
        )
        st.caption(
            "Estimated remaining operating cycles"
        )

st.caption(
    "Predicted failure within the next "
    f"{health['failure_horizon']} operating cycles."
)

# Maintenance assessment
with st.container(border=True):
    st.markdown("**Maintenance assessment**")
    if prediction["maintenance_alert"]:
        st.error(
            prediction["recommendation"]
        )
    else:
        st.success(
            prediction["recommendation"]
        )
    st.caption(
        "Predictions support maintenance decisions "
        "and do not guarantee equipment condition."
    )

# The recorded history ends before the actual failure event
if current_cycle >= max_cycle:
    st.info(
        "Simulation complete — No further sensor readings available."
    )

# Identify raw sensor columns
sensor_columns = [
    column for column in data.columns
    if column.startswith("sensor_")
]

# Organize detailed monitoring information
trends_tab, prediction_tab, readings_tab, system_tab = st.tabs([
    "Sensor trends",
    "Prediction history",
    "Latest readings",
    "System details"
])

# Sensor history charts
with trends_tab:
    selected_sensors = st.multiselect(
        "Sensors",
        options=sensor_columns,
        default=["sensor_2", "sensor_3", "sensor_4"],
        format_func=lambda name: name.replace("_", " ").title()
    )
    if not selected_sensors:
        st.caption("Select a sensor to view its recorded history.")
    for index in range(0, len(selected_sensors), 2):
        chart_columns = st.columns(2)
        for column, sensor in zip(
            chart_columns,
            selected_sensors[index:index + 2]
        ):
            with column:
                st.markdown(
                    f"**{sensor.replace('_', ' ').title()}**"
                )
                figure = sensor_chart(history, sensor)
                st.plotly_chart(
                    figure,
                    width="stretch",
                    config={"displaylogo": False},
                    key=f"chart_{sensor}"
                )

# Recorded prediction history
with prediction_tab:
    # Exclude later predictions when inspecting an earlier cycle
    available_predictions = [
        result
        for cycle, result in state.predictions.items()
        if cycle <= current_cycle
    ]
    records = pd.DataFrame(available_predictions)
    records = records.sort_values(
        "current_cycle"
    ).reset_index(drop=True)
    st.markdown("**Failure probability over time**")
    figure = prediction_history_chart(
        records,
        prediction["threshold"]
    )
    st.plotly_chart(
        figure,
        width="stretch",
        config={"displaylogo": False},
        key="prediction_history"
    )
    # Remaining useful life trend
    st.markdown("**Estimated remaining useful life**")
    rul_trend = px.line(
        records,
        x="current_cycle",
        y="estimated_rul",
        markers=len(records) == 1,
        labels={
            "current_cycle": "Operating cycle",
            "estimated_rul": "Estimated RUL (cycles)"
        }
    )
    rul_trend.update_traces(
        line=dict(color="#356B78", width=2)
    )
    rul_trend.update_layout(
        height=240,
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )
    rul_trend.update_yaxes(
        range=[0, 125],
        gridcolor="#DEE4E2",
        zeroline=False
    )
    rul_trend.update_xaxes(showgrid=False)
    st.plotly_chart(
        rul_trend,
        width="stretch",
        config={"displaylogo": False},
        key="rul_history"
    )
    # Summary of the generated predictions
    count_col, alerts_col = st.columns(2)
    count_col.metric(
        "Processed cycles",
        len(records)
    )
    alerts_col.metric(
        "Maintenance alerts",
        int(records["maintenance_alert"].sum())
    )
    st.caption(
        "Only processed cycles are displayed. "
        "Unprocessed cycles are not estimated or interpolated."
    )
    # Display recorded prediction results
    prediction_table = records[[
        "current_cycle",
        "failure_probability",
        "estimated_rul",
        "maintenance_alert"
    ]].copy()
    prediction_table["failure_probability"] *= 100
    prediction_table.columns = [
        "Cycle",
        "Failure risk (%)",
        "Estimated RUL",
        "Maintenance alert"
    ]
    st.dataframe(
        prediction_table,
        width="stretch",
        hide_index=True
    )
    st.download_button(
        "Download prediction history",
        data=prediction_table.to_csv(index=False),
        file_name=f"engine_{engine_id:03d}_predictions.csv",
        mime="text/csv"
    )

# Current raw sensor measurements
with readings_tab:
    st.caption(
        f"Engine {engine_id:03d} · Cycle {current_cycle}"
    )
    latest = history[sensor_columns].tail(1).T
    latest.columns = ["Reading"]
    latest.index = [
        name.replace("_", " ").title()
        for name in latest.index
    ]
    latest.index.name = "Sensor"
    st.dataframe(
        latest,
        width="stretch",
        height=420
    )

# Model metadata and service monitoring
with system_tab:
    model_col, service_col = st.columns(2)
    with model_col:
        st.subheader("Model")
        st.write(
            f"**Classifier:** {prediction['model_name']}"
        )
        st.write(
            f"**Version:** {prediction['model_version']}"
        )
        st.write(
            f"**Threshold:** {prediction['threshold']}"
        )
        st.write(
            f"**Predicted class:** {prediction['predicted_class']}"
        )
        st.write("**Registry:** MLflow")

    with service_col:
        st.subheader("Service")
        st.write("**API status:** Connected")
        st.write(
            "**Data source:** NASA C-MAPSS FD001"
        )
        st.write(
            "**Operating mode:** Historical simulation"
        )
        st.write(
            f"**Available readings:** {len(history)}"
        )
        st.write(
            f"**Processed cycles:** {len(state.predictions)}"
        )
        st.write(
            "**Prediction service:** FastAPI"
        )
        st.write(
            "**Prediction log:** simulation_predictions.csv"
        )

st.divider()
st.caption(
    "Engine condition monitoring · Predictive Maintenance System"
)

# Schedule the next cycle while automatic playback is active
if state.playing and current_cycle < max_cycle:
    interval = 1 / playback_speed
    # Wait for the next playback interval without blocking the app
    next_update = time.monotonic() + interval
    @st.fragment(run_every=interval)
    def replay_timer():
        if (
            state.playing
            and time.monotonic() >= next_update
        ):
            next_cycle(max_cycle)
            st.rerun()

    replay_timer()