"""
app.py
------
Component 1B: Interactive Streamlit Web Application for Indian Pre-Owned Car Valuation.

Features:
- @st.cache_resource model loading for sub-50ms inference.
- Cascading Maker -> Model dropdowns to prevent invalid combinations.
- Dynamic Valuation Banding (±5% fair market deal range).
- Batch CSV Upload & Download Tab (Test_Data_Set.csv scoring).
- Market Insights Dashboard with native Streamlit charts.
"""

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Import CarDataCleaner so joblib can deserialize the saved pipeline cleanly
from preprocessing import CarDataCleaner  # noqa: F401

# ==============================================================================
# 1. PAGE SETUP & CACHED RESOURCE LOADING
# ==============================================================================
st.set_page_config(
    page_title="Indian Pre-Owned Car Valuation",
    page_icon="🚗",
    layout="wide",
)


@st.cache_resource
def load_artifacts():
    """Loads the serialized ML pipeline and UI metadata once on app startup."""
    pipeline = joblib.load("car_price_pipeline.joblib")
    metadata = joblib.load("app_metadata.joblib")
    return pipeline, metadata


model, meta = load_artifacts()

st.title("🚗 Indian Pre-Owned Car Price Predictor")
st.caption(
    "End-to-End ML Valuation Engine | Real-Time ±5% Fair Deal Banding, "
    "Batch CSV Inference & Depreciation Analytics"
)

# Three-tab layout covering Single Prediction, Batch Processing, and Visual Analytics
tab_single, tab_batch, tab_insights = st.tabs([
    "🎯 Single Car Valuation",
    "📂 Batch CSV Prediction",
    "📊 Visual Insights Dashboard",
])


# ==============================================================================
# 2. TAB 1: SINGLE VEHICLE VALUATION WITH ±5% VALUATION BANDING
# ==============================================================================
with tab_single:
    st.subheader("Configure Vehicle Specifications")

    col1, col2, col3 = st.columns(3)

    with col1:
        # Cascading Maker -> Model dropdowns
        makers = sorted(list(meta["maker_models"].keys()))
        selected_maker = st.selectbox("Manufacturer (Maker)", makers)
        valid_models = sorted(meta["maker_models"].get(selected_maker, ["Unknown"]))
        selected_model = st.selectbox("Model", valid_models)
        selected_location = st.selectbox("City / Location", meta["locations"])
        owner_type = st.selectbox(
            "Owner Type", ["First", "Second", "Third", "Fourth & Above"]
        )

    with col2:
        age_of_car = st.slider("Age of Car (Years)", min_value=0, max_value=25, value=4)
        distance = st.slider(
            "Kilometers Driven (km)",
            min_value=0,
            max_value=300000,
            value=45000,
            step=1000,
        )
        fuel_type = st.selectbox("Fuel Type", meta["fuel_types"])
        transmission = st.selectbox("Transmission", meta["transmissions"])

    with col3:
        body_type = st.selectbox("Body Type", meta["body_types"])
        engine_cc = st.number_input(
            "Engine Displacement (cc)", min_value=600, max_value=6000, value=1197, step=50
        )
        engine_bhp = st.number_input(
            "Engine Power (bhp)", min_value=30, max_value=600, value=82, step=5
        )
        audit_rating = st.slider(
            "Vroom Audit Rating", min_value=1.0, max_value=10.0, value=8.0, step=0.1
        )

    c_door, c_seat = st.columns(2)
    door_count = c_door.selectbox("Door Count", [2, 4, 5], index=1)
    seat_count = c_seat.selectbox("Seat Count", [2, 4, 5, 6, 7, 8], index=2)

    if st.button("Estimate Fair Market Price", type="primary", use_container_width=True):
        # Assemble single-row input DataFrame matching training feature names
        input_df = pd.DataFrame([{
            "Maker": selected_maker,
            "model": selected_model,
            "Location": selected_location,
            "Distance": distance,
            "Owner Type": owner_type,
            "Age of car": age_of_car,
            "engine_displacement": engine_cc,
            "engine_power": engine_bhp,
            "body_type": body_type,
            "Vroom Audit Rating": audit_rating,
            "transmission": transmission,
            "door_count": door_count,
            "seat_count": seat_count,
            "fuel_type": fuel_type,
        }])

        # Execute pipeline prediction and calculate ±5% fair market range
        pred_price = float(np.clip(model.predict(input_df)[0], 25000, None))
        low_band = pred_price * 0.95
        high_band = pred_price * 1.05

        st.divider()
        st.markdown("### Valuation Results & Fair Market Range (±5%)")
        m1, m2, m3 = st.columns(3)
        m1.metric("Lower Fair Bound (-5%)", f"₹ {low_band:,.0f}")
        m2.metric("Estimated Market Price", f"₹ {pred_price:,.0f}", delta="Fair Benchmark")
        m3.metric("Upper Fair Bound (+5%)", f"₹ {high_band:,.0f}")


# ==============================================================================
# 3. TAB 2: BATCH CSV PROCESSING (BULK SCORING & SUBMISSION EXPORT)
# ==============================================================================
with tab_batch:
    st.subheader("Bulk Valuation via Test_Data_Set.csv")
    st.markdown(
        "Upload a CSV file matching the `Test_Data_Set.csv` schema to run bulk predictions "
        "and download a formatted `(ID, Price)` submission file."
    )

    uploaded_file = st.file_uploader("Upload Test CSV File", type=["csv"])

    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        st.info(f"Loaded **{len(batch_df):,}** vehicles for batch scoring.")

        if st.button("Run Batch Predictions", type="primary"):
            preds = np.clip(model.predict(batch_df), 25000, None)
            output_df = pd.DataFrame({
                "ID": (
                    batch_df["ID"]
                    if "ID" in batch_df.columns
                    else range(1, len(batch_df) + 1)
                ),
                "Price": np.round(preds, 2),
                "Fair_Range_Low (-5%)": np.round(preds * 0.95, 2),
                "Fair_Range_High (+5%)": np.round(preds * 1.05, 2),
            })

            st.dataframe(output_df.head(20), use_container_width=True)

            # Export clean (ID, Price) CSV matching Sample_Submission.csv format
            csv_bytes = output_df[["ID", "Price"]].to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Download Submission CSV (ID, Price)",
                data=csv_bytes,
                file_name="Predicted_Car_Prices.csv",
                mime="text/csv",
            )


# ==============================================================================
# 4. TAB 3: VISUAL INSIGHTS DASHBOARD
# ==============================================================================
with tab_insights:
    st.subheader("Market Depreciation & Pricing Trends")
    stats_df = meta["sample_stats"]

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Average Resale Price by Car Age (Years)**")
        age_trend = stats_df.groupby("Age of car")["Price"].mean().reset_index()
        st.line_chart(age_trend, x="Age of car", y="Price")

    with col_b:
        st.markdown("**Average Resale Price by Ownership Tier**")
        owner_trend = stats_df.groupby("Owner Type")["Price"].mean().reset_index()
        st.bar_chart(owner_trend, x="Owner Type", y="Price")

    st.markdown("**Mileage (Distance) vs. Resale Price Scatter**")
    sample_scatter = stats_df.sample(min(1000, len(stats_df)), random_state=42)
    st.scatter_chart(sample_scatter, x="Distance", y="Price", color="Owner Type")