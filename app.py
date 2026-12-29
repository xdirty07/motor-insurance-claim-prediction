
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Motor AI | Insurance Intelligence",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# 2. ARTIFACT PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"

MODEL_PATH = PROCESSED_DIR / "decision_tree_model.pkl"
SCALER_PATH = PROCESSED_DIR / "scaler.pkl"
ENCODER_PATH = PROCESSED_DIR / "encoder.pkl"


# =====================================================
# 3. LOAD ARTIFACTS
# =====================================================

@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    encoder = joblib.load(ENCODER_PATH)

    return model, scaler, encoder


try:
    model, scaler, encoder = load_artifacts()

except Exception as e:
    st.error(f"Error loading model artifacts: {e}")
    st.stop()


# =====================================================
# 4. FEATURE DEFINITIONS
# =====================================================

numerical_features = [
    "Exposure",
    "VehPower",
    "VehAge",
    "DrivAge",
    "BonusMalus",
    "Density"
]

categorical_features = [
    "Area",
    "VehBrand",
    "VehGas",
    "Region"
]


# =====================================================
# 5. CUSTOM CSS
# =====================================================

st.html("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;500;600;700;800&family=Inter:wght@300;400;500;600;700;800&display=swap');

.stApp {
    background:
        radial-gradient(circle at 15% 10%, #10283b 0%, transparent 35%),
        radial-gradient(circle at 90% 80%, #101d32 0%, transparent 35%),
        #070b14;
    color: #e8f0fa;
    font-family: 'Inter', sans-serif;
}

header[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: #0b1220;
    border-right: 1px solid #1b3549;
}

[data-testid="stSidebar"] * {
    color: #dce8f5;
}

.hero-title {
    font-family: 'Orbitron', sans-serif;
    font-size: clamp(30px, 5vw, 55px);
    font-weight: 800;
    line-height: 1.25;
    letter-spacing: 2px;
    color: #f2f8ff;
    text-shadow: 0 0 25px rgba(0, 220, 255, 0.25);
    margin-top: 12px;
}

.hero-description {
    color: #91a8bd;
    font-size: 16px;
    line-height: 1.8;
    margin-top: 18px;
    max-width: 650px;
}

.eyebrow {
    color: #00d9ff;
    font-family: 'Orbitron', sans-serif;
    font-size: 12px;
    letter-spacing: 3px;
    font-weight: 600;
    margin-bottom: 15px;
}

.metric-card {
    background: linear-gradient(135deg, #101f30, #0b1422);
    border: 1px solid #1c4054;
    border-radius: 14px;
    padding: 22px;
    min-height: 120px;
}

.metric-label {
    color: #8ba6bd;
    font-size: 12px;
    letter-spacing: 1.5px;
    text-transform: uppercase;
}

.metric-value {
    color: #00dcff;
    font-family: 'Orbitron', sans-serif;
    font-size: 25px;
    font-weight: 700;
    margin-top: 12px;
}

.section-heading {
    font-family: 'Orbitron', sans-serif;
    color: #00dcff;
    letter-spacing: 2px;
    font-size: 17px;
    font-weight: 700;
}

.stButton > button {
    background: linear-gradient(90deg, #00bcd4, #00e5ff);
    color: #06111b;
    border: none;
    border-radius: 8px;
    font-weight: 800;
    min-height: 48px;
    letter-spacing: 1px;
    width: 100%;
}

.stButton > button:hover {
    background: #6af0ff;
    color: #06111b;
    box-shadow: 0 0 20px rgba(0, 220, 255, 0.3);
}

div[data-testid="stForm"] {
    background: #0d1725;
    border: 1px solid #1c3b50;
    border-radius: 14px;
    padding: 22px;
}

div[data-testid="stMetric"] {
    background: #101f30;
    border: 1px solid #1c4054;
    padding: 15px;
    border-radius: 12px;
}

div[data-testid="stMetricLabel"] {
    color: #9bb3c8;
}

div[data-testid="stMetricValue"] {
    color: #00dcff;
}

hr {
    border-color: #1b3549;
}

</style>
""")


# =====================================================
# 6. SIDEBAR
# =====================================================

with st.sidebar:

    st.html("""
    <div style="text-align:center; padding:20px 0;">

        <div style="
            font-family:Orbitron, sans-serif;
            font-size:25px;
            font-weight:800;
            color:#00dcff;">
            MOTOR AI
        </div>

        <div style="
            font-size:10px;
            letter-spacing:3px;
            color:#8ba6bd;
            margin-top:8px;">
            INTELLIGENCE SYSTEM
        </div>

    </div>
    """)

    st.divider()

    st.markdown("### SYSTEM STATUS")

    st.success("Model Loaded")
    st.success("Preprocessing Ready")
    st.success("Prediction Engine Online")

    st.divider()

    st.markdown("### PROJECT INFORMATION")

    st.write("**Project:** Motor Insurance Claim Prediction")
    st.write("**Model:** Decision Tree Classifier")
    st.write("**Framework:** Streamlit")
    st.write("**Domain:** Machine Learning")

    st.divider()

    st.caption("VERSION 1.0.0")


# =====================================================
# 7. HERO SECTION
# =====================================================

st.html("""
<div class="eyebrow">
    ◈ NEXT GENERATION INSURANCE AI
</div>

<div class="hero-title">
    MOTOR INSURANCE<br>
    INTELLIGENCE SYSTEM
</div>

<div class="hero-description">
    Predict. Analyze. Protect.<br>
    An intelligent machine learning platform
    for motor insurance claim prediction.
</div>
""")

st.write("")
st.write("")


# =====================================================
# 8. DASHBOARD METRICS
# =====================================================

col1, col2, col3 = st.columns(3)

with col1:
    st.html("""
    <div class="metric-card">
        <div class="metric-label">MODEL TYPE</div>
        <div class="metric-value">DECISION TREE</div>
    </div>
    """)

with col2:
    st.html("""
    <div class="metric-card">
        <div class="metric-label">INPUT FEATURES</div>
        <div class="metric-value">47</div>
    </div>
    """)

with col3:
    st.html("""
    <div class="metric-card">
        <div class="metric-label">PREDICTION TYPE</div>
        <div class="metric-value">BINARY</div>
    </div>
    """)

st.write("")
st.write("")


# =====================================================
# 9. ABOUT THE SYSTEM
# =====================================================

st.html("""
<div class="section-heading">
    ◈ ABOUT THE SYSTEM
</div>
""")

with st.container(border=True):

    st.write(
        "Motor AI is a machine learning-based platform "
        "designed to predict the possibility of a motor "
        "insurance claim using vehicle and driver information."
    )

    st.write(
        "The application uses a trained Decision Tree model "
        "along with the same preprocessing pipeline used "
        "during model development."
    )

st.write("")
st.write("")


# =====================================================
# 10. PREDICTION TERMINAL
# =====================================================

st.html("""
<div class="section-heading">
    ◈ PREDICTION TERMINAL
</div>
""")

st.caption(
    "Enter vehicle and driver information to generate a claim prediction."
)


# =====================================================
# 11. INPUT FORM
# =====================================================

with st.form("prediction_form"):

    st.markdown("### VEHICLE INFORMATION")

    col1, col2 = st.columns(2)

    with col1:

        exposure = st.number_input(
            "Exposure",
            min_value=0.01,
            value=0.75,
            step=0.01
        )

        veh_power = st.number_input(
            "Vehicle Power",
            min_value=1,
            value=6,
            step=1
        )

        veh_age = st.number_input(
            "Vehicle Age",
            min_value=0,
            value=2,
            step=1
        )

    with col2:

        density = st.number_input(
            "Density",
            min_value=0,
            value=54,
            step=1
        )

        area_options = list(encoder.categories_[0])

        area_default = (
            area_options.index("B")
            if "B" in area_options else 0
        )

        area = st.selectbox(
            "Area",
            options=area_options,
            index=area_default
        )

        brand_options = list(encoder.categories_[1])

        brand_default = (
            brand_options.index("B12")
            if "B12" in brand_options else 0
        )

        veh_brand = st.selectbox(
            "Vehicle Brand",
            options=brand_options,
            index=brand_default
        )

    st.markdown("### DRIVER INFORMATION")

    col3, col4 = st.columns(2)

    with col3:

        driv_age = st.number_input(
            "Driver Age",
            min_value=18,
            value=52,
            step=1
        )

        bonus_malus = st.number_input(
            "Bonus Malus",
            min_value=50,
            value=50,
            step=1
        )

    with col4:

        gas_options = list(encoder.categories_[2])

        gas_default = (
            gas_options.index("Diesel")
            if "Diesel" in gas_options else 0
        )

        veh_gas = st.selectbox(
            "Fuel Type",
            options=gas_options,
            index=gas_default
        )

        region_options = list(encoder.categories_[3])

        region_default = (
            region_options.index("R22")
            if "R22" in region_options else 0
        )

        region = st.selectbox(
            "Region",
            options=region_options,
            index=region_default
        )

    st.write("")

    submitted = st.form_submit_button(
        "◈ GENERATE PREDICTION"
    )


# =====================================================
# 12. PREDICTION LOGIC
# =====================================================

if submitted:

    input_data = pd.DataFrame({

        "Exposure": [exposure],
        "VehPower": [veh_power],
        "VehAge": [veh_age],
        "DrivAge": [driv_age],
        "BonusMalus": [bonus_malus],
        "Density": [density],

        "Area": [area],
        "VehBrand": [veh_brand],
        "VehGas": [veh_gas],
        "Region": [region]

    })

    try:

        numerical_scaled = scaler.transform(
            input_data[numerical_features]
        )

        categorical_encoded = encoder.transform(
            input_data[categorical_features]
        )

        final_input = np.concatenate(
            [numerical_scaled, categorical_encoded],
            axis=1
        )

        if final_input.shape[1] != model.n_features_in_:
            raise ValueError(
                f"Expected {model.n_features_in_} features, "
                f"received {final_input.shape[1]}"
            )

        prediction = model.predict(final_input)[0]

        probabilities = model.predict_proba(final_input)[0]

        claim_class_index = list(model.classes_).index(1)

        probability = probabilities[claim_class_index]

        st.divider()

        st.html("""
        <div class="section-heading">
            ◈ PREDICTION RESULT
        </div>
        """)

        result_col1, result_col2 = st.columns(2)

        with result_col1:

            if prediction == 1:
                st.error("CLAIM PREDICTED")
                st.markdown("### Claim Detected")

            else:
                st.success("NO CLAIM PREDICTED")
                st.markdown("### No Claim Detected")

        with result_col2:

            st.metric(
                label="CLAIM PROBABILITY",
                value=f"{probability * 100:.2f}%"
            )

        st.progress(float(probability))

        st.caption(
            "This is a machine learning model estimate, "
            "not a guaranteed real-world claim outcome."
        )

    except Exception as e:

        st.error(f"Prediction error: {e}")


# =====================================================
# 13. FOOTER
# =====================================================

st.divider()

st.html("""
<div style="
    text-align:center;
    padding:30px 0;
    font-family:Inter, sans-serif;
">

    <div style="
        font-family:Orbitron, sans-serif;
        font-size:23px;
        font-weight:800;
        color:#00dcff;
    ">
        MOTOR AI
    </div>

    <div style="
        color:#8ba6bd;
        font-size:11px;
        letter-spacing:3px;
        margin-top:15px;
    ">
        DESIGNED &amp; DEVELOPED BY
    </div>

    <div style="
        font-family:Orbitron, sans-serif;
        font-size:20px;
        font-weight:700;
        color:#f2f8ff;
        margin-top:8px;
    ">
        AMIT SINGH
    </div>

    <div style="
        color:#00dcff;
        font-size:12px;
        margin-top:5px;
    ">
        ( MERABABU )
    </div>

    <div style="
        color:#718ba2;
        font-size:10px;
        letter-spacing:2px;
        margin-top:20px;
    ">
        FUTURE MOBILITY INTELLIGENCE
    </div>

    <div style="
        color:#718ba2;
        font-size:10px;
        letter-spacing:2px;
        margin-top:5px;
    ">
        POWERED BY MACHINE LEARNING
    </div>

</div>
""")
