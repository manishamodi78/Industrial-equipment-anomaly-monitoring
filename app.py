

# EQUIPMENT PULSE DASHBOARD


# 1. Import Libraries

import streamlit as st
import pandas as pd
import joblib


# 2. Page Configuration

st.set_page_config(
    page_title="Equipment Pulse",
    layout="wide"
)


# 3. Dashboard Styling

st.markdown("""
<style>

.stApp {
    background-color: #F3F6FC;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #14243A;
}

/* Sidebar Text */
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] p {
    color: white !important;
}

/* Dropdown */
[data-testid="stSidebar"] [data-baseweb="select"] > div {
    background-color: #243B55 !important;
    border: 1px solid #7893B0 !important;
}

/* Dropdown Text */
[data-testid="stSidebar"] [data-baseweb="select"] * {
    color: white !important;
    -webkit-text-fill-color: white !important;
}

/* Dropdown Arrow */
[data-testid="stSidebar"] [data-baseweb="select"] svg {
    fill: white !important;
}

/* Dropdown Options */
[data-baseweb="popover"] [role="option"] {
    background-color: #243B55 !important;
    color: white !important;
}

/* Metric Cards */
div[data-testid="stMetric"] {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #DCE5F0;
    box-shadow: 0px 3px 10px rgba(0,0,0,0.05);
}

/* Headings */
h1 {
    color: #14243A;
}

h2, h3 {
    color: #203A5B;
}

</style>
""", unsafe_allow_html=True)


# 4. Load Dataset and Models

data = pd.read_csv("dashboard_data.csv")

models = joblib.load("equipment_models.pkl")


# 5. Prepare Data

X = data.drop("faulty", axis=1)

X = pd.get_dummies(
    X,
    columns=["equipment", "location"],
    dtype=int
)

X = X.reindex(
    columns=models["columns"],
    fill_value=0
)

X_scaled = models["scaler"].transform(X)


# 6. Predict Equipment Conditions

data["Isolation Forest"] = [
    1 if x == -1 else 0
    for x in models["if"].predict(X_scaled)
]

data["One-Class SVM"] = [
    1 if x == -1 else 0
    for x in models["svm"].predict(X_scaled)
]

data["LOF"] = [
    1 if x == -1 else 0
    for x in models["lof"].predict(X_scaled)
]


# 7. Dashboard Header

st.title("EQUIPMENT PULSE")

st.subheader("Industrial Equipment Anomaly Monitoring")

st.write(
    "Monitor industrial equipment conditions "
    "using sensor data and machine learning."
)

st.markdown("---")


# 8. Sidebar Filters

st.sidebar.title("Dashboard Controls")

equipment = ["All"] + sorted(
    data["equipment"].unique().tolist()
)

location = ["All"] + sorted(
    data["location"].unique().tolist()
)

selected_equipment = st.sidebar.selectbox(
    "Select Equipment",
    equipment
)

selected_location = st.sidebar.selectbox(
    "Select Location",
    location
)


# 9. Filter Data

filtered = data.copy()

if selected_equipment != "All":
    filtered = filtered[
        filtered["equipment"] == selected_equipment
    ]

if selected_location != "All":
    filtered = filtered[
        filtered["location"] == selected_location
    ]


# 10. Equipment Overview

st.header("Equipment Overview")

total = len(filtered)

normal = (filtered["faulty"] == 0).sum()

faulty = (filtered["faulty"] == 1).sum()

col1, col2, col3 = st.columns(3)

col1.metric("Total Records", total)

col2.metric("Normal Records", normal)

col3.metric("Faulty Records", faulty)


# 11. Sensor Readings

st.markdown("---")

st.header("Sensor Readings")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Temperature",
    f"{filtered['temperature'].mean():.2f}"
)

col2.metric(
    "Pressure",
    f"{filtered['pressure'].mean():.2f}"
)

col3.metric(
    "Vibration",
    f"{filtered['vibration'].mean():.2f}"
)

col4.metric(
    "Humidity",
    f"{filtered['humidity'].mean():.2f}"
)


# 12. Sensor Analysis

st.markdown("---")

st.header("Sensor Analysis")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Temperature Analysis")
    st.line_chart(
        filtered["temperature"].reset_index(drop=True)
    )

with col2:
    st.subheader("Pressure Analysis")
    st.line_chart(
        filtered["pressure"].reset_index(drop=True)
    )

col3, col4 = st.columns(2)

with col3:
    st.subheader("Vibration Analysis")
    st.line_chart(
        filtered["vibration"].reset_index(drop=True)
    )

with col4:
    st.subheader("Humidity Analysis")
    st.line_chart(
        filtered["humidity"].reset_index(drop=True)
    )


# 13. Model Comparison

st.markdown("---")

st.header("Model Comparison")

models_list = [
    "Isolation Forest",
    "One-Class SVM",
    "LOF"
]

model_counts = [
    (filtered[name] == 1).sum()
    for name in models_list
]

model_df = pd.DataFrame({
    "Model": models_list,
    "Faulty Records": model_counts
})

st.bar_chart(
    model_df.set_index("Model")
)

st.dataframe(
    model_df,
    use_container_width=True,
    hide_index=True
)


# 14. Actual vs Predicted Status

st.markdown("---")

st.header("Actual vs Predicted Status")

selected_model = st.selectbox(
    "Choose Model",
    models_list
)

comparison = filtered.copy()

comparison["Actual Status"] = comparison["faulty"].map({
    0: "Normal",
    1: "Faulty"
})

comparison["Predicted Status"] = comparison[selected_model].map({
    0: "Normal",
    1: "Faulty"
})

result = pd.crosstab(
    comparison["Actual Status"],
    comparison["Predicted Status"]
)

st.dataframe(
    result,
    use_container_width=True
)


# 15. Equipment Report

st.markdown("---")

st.header("Equipment Monitoring Report")

report = comparison[
    [
        "equipment",
        "location",
        "temperature",
        "pressure",
        "vibration",
        "humidity",
        "Actual Status",
        "Predicted Status"
    ]
]

st.dataframe(
    report,
    use_container_width=True,
    hide_index=True
)


# 16. Download Report

st.markdown("---")

st.header("Download Report")

st.download_button(
    "Download Equipment Report",
    data=report.to_csv(index=False),
    file_name="equipment_monitoring_report.csv",
    mime="text/csv"
)


# 17. Footer

st.markdown("---")

st.caption(
    "Equipment Pulse | Industrial Equipment Monitoring Project"
)

st.caption(
    "Developed using Python, Streamlit and Machine Learning."
)
