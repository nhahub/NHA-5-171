"""Monitoring dashboard for data quality and prediction performance."""
import streamlit as st
import plotly.express as px
from deployment.monitoring import (
    load_reference_data,
    generate_monitoring_report,
    REQUEST_WINDOW,
    MIN_DRIFT_SAMPLES,
    MIN_DRIFT_ENGINES,
    DRIFT_THRESHOLD,
)

st.set_page_config(
    page_title="System Monitoring",
    layout="wide",
    initial_sidebar_state="expanded"
)
# Match the main dashboard layout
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
        [data-testid="stVerticalBlock"] {
            gap: 0.75rem;
        }
        h1 {
            font-size: 2rem !important;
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
def get_reference_data():
    """Cache training sensor readings for drift comparisons."""
    return load_reference_data()

def format_percentage(value):
    """Format a percentage or indicate unavailable data."""
    if value is None:
        return "N/A"
    return f"{value:.1%}"

def format_latency(value):
    """Format request latency in milliseconds."""
    if value is None:
        return "N/A"
    return f"{value:.1f} ms"

# Page heading
st.caption("PREDICTIVE MAINTENANCE / MLOPS")
heading, refresh = st.columns([5, 1])
with heading:
    st.title("System monitoring")
    st.caption(
        "Prediction service performance and sensor distribution checks"
    )
with refresh:
    st.button("Refresh", width="stretch")

# Load the latest monitoring information
try:
    reference = get_reference_data()
    statistics, drift, records = generate_monitoring_report(
        reference
    )
except Exception as error:
    st.error(
        f"Unable to generate monitoring report: {error}"
    )
    st.stop()

if records.empty:
    st.info(
        "No prediction requests recorded. "
        "Run the engine simulation to collect monitoring data."
    )
    st.stop()

st.caption(
    f"Monitoring window: latest {len(records)} requests "
    f"(maximum {REQUEST_WINDOW})."
)

# Prediction service overview
st.divider()
st.subheader("Service overview")
first, second, third, fourth = st.columns(4)
first.metric(
    "Prediction requests",
    statistics["total_requests"]
)
second.metric(
    "Success rate",
    format_percentage(statistics["success_rate"])
)
third.metric(
    "Average latency",
    format_latency(statistics["average_latency_ms"])
)
fourth.metric(
    "Maintenance alerts",
    statistics["maintenance_alerts"]
)

# Detailed monitoring sections
service_tab, drift_tab, model_tab, logs_tab = st.tabs([
    "API performance",
    "Sensor monitoring",
    "Model monitoring",
    "Request logs"
])

# API reliability and processing latency
with service_tab:
    st.subheader("Request statistics")
    first, second, third = st.columns(3)
    first.metric(
        "Successful requests",
        statistics["successful_requests"]
    )
    second.metric(
        "Invalid requests",
        statistics["invalid_requests"]
    )
    third.metric(
        "Server errors",
        statistics["server_errors"]
    )
    if statistics["server_errors"] > 0:
        st.warning(
            "Server errors were detected in the monitoring window."
        )
    else:

        st.success("No server errors recorded.")

    if statistics["invalid_requests"] > 0:

        st.info(
            "Some requests failed input validation. "
            "Validation tests may also contribute to this count."
        )

    st.caption(
        "95th percentile latency: "
        f"{format_latency(statistics['p95_latency_ms'])}"
    )

    # Arrange requests in chronological order
    chronological = records.sort_values("id").copy()
    chronological["timestamp"] = px.pd.to_datetime(
        chronological["timestamp"],
        utc=True
    ) if False else chronological["timestamp"]
    latency_chart = px.line(
        chronological,
        x="id",
        y="latency_ms",
        labels={
            "id": "Request ID",
            "latency_ms": "Latency (ms)"
        },
        title="Prediction request latency"
    )
    latency_chart.update_traces(
        line=dict(color="#356B78", width=1.8)
    )
    latency_chart.update_layout(
        height=300,
        margin=dict(l=10, r=10, t=45, b=10)
    )
    st.plotly_chart(
        latency_chart,
        width="stretch",
        config={"displaylogo": False}
    )
    # Display request outcome distribution
    outcomes = (
        records["status_code"]
        .value_counts()
        .rename_axis("Status code")
        .reset_index(name="Requests")
    )
    outcomes["Status code"] = (
        outcomes["Status code"].astype(str)
    )
    status_chart = px.bar(
        outcomes,
        x="Status code",
        y="Requests",
        color="Status code",
        color_discrete_map={
            "200": "#4F8264",
            "422": "#BD9148",
            "500": "#B54747",
            "503": "#B54747"
        },
        title="HTTP request outcomes"
    )
    status_chart.update_layout(
        height=260,
        showlegend=False,
        margin=dict(l=10, r=10, t=45, b=10)
    )
    status_chart.update_xaxes(type="category")
    st.plotly_chart(
        status_chart,
        width="stretch",
        config={"displaylogo": False}
    )

# Sensor quality and distribution monitoring
with drift_tab:
    st.subheader("Sensor distribution monitoring")
    sample_count = int(drift["sample_count"].max())
    engine_count = int(drift["engine_count"].max())
    drift_count = int(
        (drift["status"] == "Drift detected").sum()
    )
    range_count = int(
        (drift["outside_range_count"] > 0).sum()
    )
    insufficient_data = (
        (drift["status"] == "Insufficient data").any()
    )
    first, second, third, fourth = st.columns(4)
    first.metric(
        "Unique observations",
        sample_count
    )
    second.metric(
        "Engines represented",
        engine_count
    )
    third.metric(
        "Sensors with drift",
        drift_count if not insufficient_data else "N/A"
    )
    fourth.metric(
        "Sensors outside range",
        range_count
    )
    if insufficient_data:
        st.info(
            f"Fleet-level drift requires at least {MIN_DRIFT_SAMPLES} "
            f"unique observations across {MIN_DRIFT_ENGINES} or more "
            "independent engines. A single-engine replay is not enough "
            "to establish fleet-wide sensor drift."
        )
    elif drift_count > 0:
        st.warning(
            f"Distribution changes detected in {drift_count} sensors."
        )
    else:
        st.success(
            "No fleet-level sensor drift detected at the configured threshold."
        )

    if range_count > 0:
        st.warning(
            f"{range_count} sensors contain readings outside "
            "their historical training ranges."
        )

    evaluated = drift.dropna(
        subset=["drift_score"]
    ).sort_values("drift_score")

    if not evaluated.empty:
        drift_chart = px.bar(
            evaluated,
            x="drift_score",
            y="sensor",
            orientation="h",
            color="status",
            color_discrete_map={
                "Drift detected": "#BD9148",
                "No drift detected": "#356B78"
            },
            labels={
                "drift_score": "KS statistic",
                "sensor": "Sensor"
            }
        )

        drift_chart.add_vline(
            x=DRIFT_THRESHOLD,
            line_dash="dash",
            line_color="#B54747",
            annotation_text="Drift threshold"
        )

        drift_chart.update_layout(
            height=430,
            showlegend=False,
            margin=dict(l=10, r=10, t=25, b=10)
        )

        drift_chart.update_xaxes(
            range=[0, 1]
        )

        st.plotly_chart(
            drift_chart,
            width="stretch",
            config={"displaylogo": False}
        )

    st.markdown("**Sensor monitoring results**")
    sensor_table = drift.rename(columns={
        "sensor": "Sensor",
        "training_min": "Training minimum",
        "training_max": "Training maximum",
        "current_mean": "Observed mean",
        "sample_count": "Observations",
        "engine_count": "Current engines",
        "reference_engine_count": "Reference engines",
        "outside_range_count": "Outside range",
        "outside_range_percent": "Outside range (%)",
        "drift_score": "KS statistic",
        "status": "Status"
    })
    st.dataframe(
        sensor_table.round(4),
        width="stretch",
        hide_index=True
    )
    st.caption(
        "Fleet-level drift compares per-engine sensor medians over a "
        "matching operating-cycle range. It requires multiple independent "
        "engines and does not classify normal single-engine degradation as "
        "fleet-wide drift. Drift alone does not establish reduced prediction accuracy."
    )

# Model prediction monitoring
with model_tab:
    st.subheader("Prediction behavior")
    first, second = st.columns(2)
    first.metric(
        "Average failure probability",
        format_percentage(
            statistics["average_probability"]
        )
    )
    second.metric(
        "Maintenance alert rate",
        format_percentage(
            statistics["alert_rate"]
        )
    )
    successful = records.loc[
        records["status_code"] == 200
    ].copy()

    if not successful.empty:
        successful["Failure probability (%)"] = (
            successful["failure_probability"] * 100
        )
        probability_chart = px.histogram(
            successful,
            x="Failure probability (%)",
            nbins=20,
            title="Recorded failure probability distribution",
            color_discrete_sequence=["#356B78"]
        )
        probability_chart.update_layout(
            height=280,
            margin=dict(l=10, r=10, t=45, b=10)
        )
        st.plotly_chart(
            probability_chart,
            width="stretch",
            config={"displaylogo": False}
        )
        st.markdown("**Model versions observed**")
        versions = (
            successful.groupby(
                ["model_name", "model_version"]
            )
            .size()
            .reset_index(name="Predictions")
        )
        st.dataframe(
            versions,
            width="stretch",
            hide_index=True
        )

    st.divider()
    st.subheader("Model performance")
    st.info(
        "Live precision, recall, F1-score and ROC-AUC "
        "require confirmed failure outcomes. These metrics "
        "are unavailable for the current sensor replay."
    )
    st.write(
        "Recorded offline evaluation results are available "
        "in the MLflow experiment tracking interface."
    )
    st.caption(
        "Maintenance alert frequency is not a measure "
        "of model accuracy."
    )

# Recent prediction requests
with logs_tab:
    st.subheader("Recent prediction requests")
    log_columns = [
        "timestamp",
        "engine_id",
        "current_cycle",
        "model_version",
        "failure_probability",
        "maintenance_alert",
        "latency_ms",
        "status_code",
        "error"
    ]
    log_table = records[log_columns].copy()
    st.dataframe(
        log_table,
        width="stretch",
        hide_index=True
    )
    st.download_button(
        "Download monitoring records",
        data=log_table.to_csv(index=False),
        file_name="prediction_monitoring.csv",
        mime="text/csv"
    )

st.divider()
st.caption(
    "Engine condition monitoring · System and model observability"
)