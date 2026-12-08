import pandas as pd
import streamlit as st
from egt_prognostics.data import make_demo_data, validate_frame
from egt_prognostics.modeling import run_forecast

st.set_page_config(page_title="Marine Engine EGT Prognostics", layout="wide")
st.title("Marine Engine Exhaust Temperature Prognostics")
st.caption("Forecasting research prototype. Built-in demo telemetry is synthetic.")
horizon = st.sidebar.slider("Forecast horizon (cycles)", 1, 20, 5)
upload = st.sidebar.file_uploader("Upload mapped engine telemetry CSV", type=["csv"])
try:
    frame = validate_frame(pd.read_csv(upload)) if upload else make_demo_data()
    with st.spinner("Building causal windows and holding out complete engines..."):
        result = run_forecast(frame, horizon=horizon)
    a, b, c = st.columns(3)
    a.metric("Model MAE", f"{result['metrics']['mae']:.2f} °C")
    b.metric("Persistence MAE", f"{result['metrics']['persistence_mae']:.2f} °C")
    c.metric("Held-out engines", result["metrics"]["test_engine_count"])
    st.json(result["metrics"])
    st.subheader("Held-out predictions")
    st.dataframe(result["predictions"].head(1000), use_container_width=True)
    st.line_chart(result["predictions"].sort_values(["engine_id", "cycle"]).head(500).set_index("cycle")[["actual_egt_c", "predicted_egt_c"]])
except Exception as exc:
    st.error(str(exc))
