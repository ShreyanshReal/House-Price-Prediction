"""
House Price Prediction — Streamlit Web App
============================================
This app loads a trained regression model (best_house_price_model.json) built on the
Kaggle "House Prices - Advanced Regression Techniques" dataset, collects house details
from the user through a clean form, and predicts the sale price.

HOW THE ENCODING PROBLEM IS SOLVED
-----------------------------------
The model was trained on a one-hot-encoded version of the dataset (pd.get_dummies),
which produces 150-250+ columns. We don't ask the user to fill in 200 fields.
Instead:
  1. We read the exact column names the model expects via `model.feature_names_in_`
     (scikit-learn / XGBoost automatically store this when trained on a DataFrame).
  2. We build a single-row DataFrame of all zeros using those exact column names.
  3. We fill in the numeric columns directly from user input.
  4. For categorical columns (which became "ColumnName_Category" after one-hot
     encoding), we set the matching column to 1 based on the user's selection.
  5. Any column not touched by the user keeps a sensible default (0 or the most
     common category), so the model always receives a complete, correctly shaped row.

Run locally with:  streamlit run app.py
"""

import xgboost as xgb
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# ============================================================
# SECTION 1: PAGE CONFIGURATION & CUSTOM STYLING
# ============================================================
# st.set_page_config must be the first Streamlit command in the script.
st.set_page_config(
    page_title="House Price Predictor",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS to give the app a clean, professional look.
st.markdown(
    """
    <style>
    /* Main title styling */
    .main-title {
        font-size: 2.4rem;
        font-weight: 700;
        color: #1f2937;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #6b7280;
        margin-bottom: 1.5rem;
    }
    /* Section headers inside the form */
    .section-header {
        font-size: 1.15rem;
        font-weight: 600;
        color: #111827;
        border-left: 4px solid #2563eb;
        padding-left: 0.6rem;
        margin-top: 1.2rem;
        margin-bottom: 0.6rem;
    }
    /* Prediction result card */
    .result-card {
        background: linear-gradient(135deg, #2563eb 0%, #1e40af 100%);
        padding: 2rem;
        border-radius: 16px;
        text-align: center;
        color: white;
        box-shadow: 0 8px 20px rgba(37, 99, 235, 0.25);
        margin-top: 1rem;
    }
    .result-price {
        font-size: 2.8rem;
        font-weight: 800;
        margin: 0.3rem 0;
    }
    .result-label {
        font-size: 1rem;
        opacity: 0.9;
        letter-spacing: 0.5px;
        text-transform: uppercase;
    }
    .footer-note {
        text-align: center;
        color: #9ca3af;
        font-size: 0.85rem;
        margin-top: 2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# SECTION 2: LOAD THE TRAINED MODEL
# ============================================================


@st.cache_resource(show_spinner="Loading trained model...")
def load_model(model_path: str):
    """
    Load the trained model from disk using native XGBoost JSON format.
    """
    if not os.path.exists(model_path):
        return None
    model = xgb.XGBRegressor()
    model.load_model(model_path)
    return model  # <-- Ye line lagana zaroori hai!

model = load_model("best_house_price_model.json")


# Stop the app early with a clear message if the model file is missing.
if model is None:
    st.error(
        f"Could not find **{MODEL_PATH}**. "
        "Please place your saved model file in the same folder as this app.py."
    )
    st.stop()

# Retrieve the exact list (and order) of columns the model was trained on.
# Both scikit-learn and XGBoost's sklearn API store this automatically when
# `.fit(X, y)` was called with a pandas DataFrame.
if hasattr(model, "feature_names_in_"):
    EXPECTED_COLUMNS = list(model.feature_names_in_)
else:
    st.error(
        "This model does not expose `feature_names_in_`, so the app cannot "
        "automatically align input columns. Please retrain and save the model "
        "using a pandas DataFrame with `.fit(X_train, y_train)`."
    )
    st.stop()

# ============================================================
# SECTION 3: DEFAULT VALUES FOR FEATURES NOT SHOWN IN THE UI
# ============================================================
# To keep the form usable, we only expose the most impactful features to the
# user. Every other column the model expects is filled with a sensible
# default here (0 for rarely-used numeric features, and the most common
# category for categorical features in the original Ames/Kaggle dataset).

NUMERIC_DEFAULTS = {
    "LowQualFinSF": 0,
    "BsmtFinSF2": 0,
    "3SsnPorch": 0,
    "ScreenPorch": 0,
    "MiscVal": 0,
    "PoolArea": 0,
    "MSSubClass": 20,      # 20 = "1-Story 1946 & Newer" (most common class)
    "BsmtFullBath": 0,
    "BsmtHalfBath": 0,
    "KitchenAbvGr": 1,
}

# Most common ("mode") category for categorical columns the user doesn't set directly.
CATEGORICAL_DEFAULTS = {
    "Street": "Pave", "Alley": "None", "LotShape": "Reg", "LandContour": "Lvl",
    "Utilities": "AllPub", "LotConfig": "Inside", "LandSlope": "Gtl",
    "Condition1": "Norm", "Condition2": "Norm", "RoofStyle": "Gable",
    "RoofMatl": "CompShg", "Exterior1st": "VinylSd", "Exterior2nd": "VinylSd",
    "MasVnrType": "None", "ExterCond": "TA", "BsmtCond": "TA",
    "BsmtExposure": "No", "BsmtFinType1": "Unf", "BsmtFinType2": "Unf",
    "Heating": "GasA", "HeatingQC": "Ex", "Electrical": "SBrkr",
    "Functional": "Typ", "FireplaceQu": "None", "GarageFinish": "Unf",
    "GarageQual": "TA", "GarageCond": "TA", "PavedDrive": "Y",
    "PoolQC": "None", "Fence": "None", "MiscFeature": "None",
}

NEIGHBORHOODS = [
    "Allahpur", "Daraganj", "Naini", "Jhunsi", "Darbangha", "Civil lines", "Teliyarganj", "Tagore Town", "George Town", "Colnelganj", "Ashok Nagar", "Chowk", "Lukerganj", "Katra", "Mumforgunj", "Rambagh", "Khuldabad"]

# ============================================================
# SECTION 4: HELPER FUNCTIONS
# ============================================================


def set_onehot(row: dict, column_prefix: str, chosen_value: str):
    """
    Marks the correct one-hot encoded column as 1, given a categorical
    field's prefix (e.g. 'Neighborhood') and the value the user chose
    (e.g. 'NAmes'). The resulting column name matches what pd.get_dummies()
    would have produced: 'Neighborhood_NAmes'.

    If the target column isn't in EXPECTED_COLUMNS, it usually means this
    value was the "baseline" category dropped by drop_first=True — in that
    case leaving all related columns at 0 is the CORRECT encoding, so we
    simply do nothing.
    """
    col_name = f"{column_prefix}_{chosen_value}"
    if col_name in row:
        row[col_name] = 1


def validate_inputs(data: dict) -> list:
    """
    Runs a series of sanity checks on the user's inputs and returns a list
    of human-readable error messages. An empty list means all inputs are valid.
    """
    errors = []

    if data["year_built"] > data["year_sold"]:
        errors.append("Year Built cannot be later than Year Sold.")

    if data["year_remod"] < data["year_built"]:
        errors.append("Year Remodeled cannot be earlier than Year Built.")

    if data["year_remod"] > data["year_sold"]:
        errors.append("Year Remodeled cannot be later than Year Sold.")

    if data["gr_liv_area"] <= 0:
        errors.append("Above Ground Living Area must be greater than 0 sq ft.")

    if data["lot_area"] <= 0:
        errors.append("Lot Area must be greater than 0 sq ft.")

    if data["total_bsmt_sf"] < 0 or data["first_flr_sf"] < 0 or data["second_flr_sf"] < 0:
        errors.append("Square footage values cannot be negative.")

    if data["garage_cars"] > 0 and data["garage_area"] <= 0:
        errors.append("Garage Area should be greater than 0 if the house has a garage.")

    if data["full_bath"] + data["half_bath"] == 0:
        errors.append("A house must have at least one bathroom (Full or Half).")

    if data["total_rooms"] < data["bedrooms"]:
        errors.append("Total Rooms Above Ground cannot be less than the number of Bedrooms.")

    return errors


def build_feature_row(data: dict) -> pd.DataFrame:
    """
    Converts the user's form inputs into a single-row DataFrame that exactly
    matches the columns (and order) the trained model expects.
    """
    # Start with every expected column set to 0 (safe default for one-hot columns).
    row = {col: 0 for col in EXPECTED_COLUMNS}

    # ---- Fill in engineered features (must match the training notebook) ----
    total_sf = data["total_bsmt_sf"] + data["first_flr_sf"] + data["second_flr_sf"]
    total_bathrooms = data["full_bath"] + 0.5 * data["half_bath"] + data["bsmt_full_bath"] + 0.5 * data["bsmt_half_bath"]
    house_age = data["year_sold"] - data["year_built"]
    years_since_remodel = data["year_sold"] - data["year_remod"]

    # ---- Direct numeric fields (only set if the model actually has this column) ----
    numeric_values = {
        "OverallQual": data["overall_qual"],
        "OverallCond": data["overall_cond"],
        "LotArea": data["lot_area"],
        "LotFrontage": data["lot_frontage"],
        "YearBuilt": data["year_built"],
        "YearRemodAdd": data["year_remod"],
        "YrSold": data["year_sold"],
        "MoSold": data["mo_sold"],
        "GrLivArea": data["gr_liv_area"],
        "TotalBsmtSF": data["total_bsmt_sf"],
        "BsmtFinSF1": data["total_bsmt_sf"],  # simplification: assume basement is finished
        "BsmtUnfSF": 0,
        "1stFlrSF": data["first_flr_sf"],
        "2ndFlrSF": data["second_flr_sf"],
        "FullBath": data["full_bath"],
        "HalfBath": data["half_bath"],
        "BsmtFullBath": data["bsmt_full_bath"],
        "BsmtHalfBath": data["bsmt_half_bath"],
        "BedroomAbvGr": data["bedrooms"],
        "TotRmsAbvGrd": data["total_rooms"],
        "Fireplaces": data["fireplaces"],
        "GarageCars": data["garage_cars"],
        "GarageArea": data["garage_area"],
        "GarageYrBlt": data["year_built"] if data["garage_cars"] > 0 else 0,
        "WoodDeckSF": data["wood_deck_sf"],
        "OpenPorchSF": data["open_porch_sf"],
        "EnclosedPorch": data["enclosed_porch"],
        "3SsnPorch": data["three_season_porch"],
        "ScreenPorch": data["screen_porch"],
        "PoolArea": 500 if data["has_pool"] else 0,
        "MasVnrArea": data["mas_vnr_area"],
        "MiscVal": data["misc_val"],
        # Engineered features created during feature engineering
        "TotalSF": total_sf,
        "TotalBathrooms": total_bathrooms,
        "HouseAge": max(house_age, 0),
        "YearsSinceRemodel": max(years_since_remodel, 0),
        "HasPool": int(data["has_pool"]),
        "HasGarage": int(data["garage_cars"] > 0),
        "HasBasement": int(data["total_bsmt_sf"] > 0),
        "HasFireplace": int(data["fireplaces"] > 0),
    }

    for col, value in numeric_values.items():
        if col in row:
            row[col] = value

    # ---- Fill remaining "rarely used" numeric defaults ----
    for col, value in NUMERIC_DEFAULTS.items():
        if col in row and row[col] == 0:
            row[col] = value

    # ---- One-hot categorical fields the user explicitly chose in the form ----
    set_onehot(row, "MSZoning", data["ms_zoning"])
    set_onehot(row, "Neighborhood", data["neighborhood"])
    set_onehot(row, "BldgType", data["bldg_type"])
    set_onehot(row, "HouseStyle", data["house_style"])
    set_onehot(row, "ExterQual", data["exter_qual"])
    set_onehot(row, "KitchenQual", data["kitchen_qual"])
    set_onehot(row, "BsmtQual", data["bsmt_qual"] if data["total_bsmt_sf"] > 0 else "None")
    set_onehot(row, "CentralAir", data["central_air"])
    set_onehot(row, "GarageType", data["garage_type"] if data["garage_cars"] > 0 else "None")
    set_onehot(row, "Foundation", data["foundation"])
    set_onehot(row, "SaleType", data["sale_type"])
    set_onehot(row, "SaleCondition", data["sale_condition"])

    # ---- One-hot categorical fields NOT shown in the UI -> use mode defaults ----
    for prefix, default_value in CATEGORICAL_DEFAULTS.items():
        set_onehot(row, prefix, default_value)

    # Build the final DataFrame with columns in the exact order the model expects.
    input_df = pd.DataFrame([row], columns=EXPECTED_COLUMNS)
    return input_df


def format_currency(value: float) -> str:
    """Formats a number as a US-dollar currency string, e.g. 1234567 -> '$1,234,567'."""
    return f"${value:,.0f}"


# ============================================================
# SECTION 5: SIDEBAR — APP INFO
# ============================================================
with st.sidebar:
    st.markdown("##  About This App")
    st.write(
        "This tool predicts a house's sale price using a machine learning model "
        
    )
    st.markdown("---")
    st.markdown("### How to use")
    st.write(
        "1. Fill in the property details in the form.\n"
        "2. Expand **Advanced Options** for extra fields (optional).\n"
        "3. Click **Predict Price**.\n"
        "4. View the estimated sale price."
    )
    st.markdown("---")
    st.caption(f"Model file: `best_house_price_model.json`")
    st.caption(f"Model type: `{type(model).__name__}`")
    st.caption(f"Number of input features: `{len(EXPECTED_COLUMNS)}`")

# ============================================================
# SECTION 6: MAIN PAGE HEADER
# ============================================================
st.markdown('<div class="main-title"> House Price Prediction</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Enter the property details below to get an instant price estimate.</div>',
    unsafe_allow_html=True,
)

# ============================================================
# SECTION 7: INPUT FORM
# ============================================================
# Using st.form batches all inputs together so the app only re-runs the
# expensive prediction logic once the user clicks "Predict Price",
# instead of on every single widget interaction.
with st.form("house_details_form"):

    # ---------------- Basic Information ----------------
    st.markdown('<div class="section-header"> Basic Information</div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    with col1:
        ms_zoning = st.selectbox(
            "Zoning Classification",
            options=["RL", "RM", "FV", "RH", "C (all)"],
            help="RL = Residential Low Density, RM = Residential Medium Density",
        )
        bldg_type = st.selectbox(
            "Building Type",
            options=["1Fam", "2FmCon", "Duplex", "TwnhsE", "Twnhs"],
        )
    with col2:
        neighborhood = st.selectbox("Neighborhood", options=sorted(NEIGHBORHOODS))
        house_style = st.selectbox(
            "House Style",
            options=["Apartment", "Penthouse", "Basement", "Farmhouse", "Corporate office", "Commercial place", "1 story home", "2 story home", "3+ story home"],
        )
    with col3:
        year_built = st.number_input("Year Built", min_value=1870, max_value=2026, value=2000, step=1)
        year_sold = st.number_input("Year Sold", min_value=1870, max_value=2026, value=2026, step=1)

    year_remod = st.number_input(
        "Year Remodeled (same as Year Built if never remodeled)",
        min_value=1870, max_value=2026, value=2000, step=1,
    )
    mo_sold = st.selectbox("Month Sold", options=list(range(1, 13)), index=5)

    # ---------------- Size & Space ----------------
    st.markdown('<div class="section-header"> Size & Space</div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    with col1:
        lot_area = st.number_input("Lot Area (sq ft)", min_value=0, value=9000, step=100)
        lot_frontage = st.number_input("Lot Frontage (linear ft of street)", min_value=0, value=65, step=1)
    with col2:
        gr_liv_area = st.number_input("Above Ground Living Area (sq ft)", min_value=0, value=1500, step=50)
        total_bsmt_sf = st.number_input("Total Basement Area (sq ft)", min_value=0, value=800, step=50)
    with col3:
        first_flr_sf = st.number_input("1st Floor Area (sq ft)", min_value=0, value=1000, step=50)
        second_flr_sf = st.number_input("2nd Floor Area (sq ft)", min_value=0, value=500, step=50)

    # ---------------- Rooms & Amenities ----------------
    st.markdown('<div class="section-header"> Rooms & Amenities</div>', unsafe_allow_html=True)
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        bedrooms = st.number_input("Bedrooms Above Ground", min_value=0, max_value=10, value=3, step=1)
        full_bath = st.number_input("Full Bathrooms", min_value=0, max_value=5, value=2, step=1)
    with col2:
        total_rooms = st.number_input("Total Rooms Above Ground", min_value=1, max_value=15, value=6, step=1)
        half_bath = st.number_input("Half Bathrooms", min_value=0, max_value=4, value=0, step=1)
    with col3:
        bsmt_full_bath = st.number_input("Basement Full Baths", min_value=0, max_value=3, value=0, step=1)
        fireplaces = st.number_input("Fireplaces", min_value=0, max_value=4, value=1, step=1)
    with col4:
        bsmt_half_bath = st.number_input("Basement Half Baths", min_value=0, max_value=2, value=0, step=1)
        central_air = st.radio("Central Air Conditioning?", options=["Y", "N"], horizontal=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        kitchen_qual = st.selectbox("Kitchen Quality", options=["Ex", "Gd", "TA", "Fa", "Po"], index=2)
    with col2:
        exter_qual = st.selectbox("Exterior Material Quality", options=["Ex", "Gd", "TA", "Fa", "Po"], index=2)
    with col3:
        bsmt_qual = st.selectbox("Basement Quality", options=["Ex", "Gd", "TA", "Fa", "Po"], index=2)

    # ---------------- Garage & Outdoor ----------------
    st.markdown('<div class="section-header"> Garage & Outdoor</div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    with col1:
        garage_cars = st.number_input("Garage Capacity (cars)", min_value=0, max_value=5, value=2, step=1)
        garage_type = st.selectbox(
            "Garage Type", options=["Attchd", "Detchd", "BuiltIn", "Basment", "CarPort", "2Types"]
        )
    with col2:
        garage_area = st.number_input("Garage Area (sq ft)", min_value=0, value=480, step=20)
        wood_deck_sf = st.number_input("Wood Deck Area (sq ft)", min_value=0, value=0, step=10)
    with col3:
        has_pool = st.checkbox("Has a Pool", value=False)
        open_porch_sf = st.number_input("Open Porch Area (sq ft)", min_value=0, value=40, step=10)

    # ---------------- Quality, Condition & Sale ----------------
    st.markdown('<div class="section-header"> Overall Quality & Sale Details</div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    with col1:
        overall_qual = st.slider("Overall Material & Finish Quality (1=Poor, 10=Excellent)", 1, 10, 6)
    with col2:
        overall_cond = st.slider("Overall Condition (1=Poor, 10=Excellent)", 1, 10, 5)
    with col3:
        foundation = st.selectbox("Foundation Type", options=["Slab", "Stone", "Wood", "Concrete", "Steel reinforcement", "Bricks"])

    col1, col2 = st.columns(2)
    with col1:
        sale_type = st.selectbox("Sale Type", options=["WD", "New", "COD", "ConLD", "CWD", "Con"])
    with col2:
        sale_condition = st.selectbox(
            "Sale Condition", options=["Normal", "Abnormal", "Partial", "Agreement", "Lease", "Rent"]
        )

    # ---------------- Advanced Options (optional, less common features) ----------------
    with st.expander("⚙️ Advanced Options (optional)"):
        col1, col2, col3 = st.columns(3)
        with col1:
            enclosed_porch = st.number_input("Enclosed Porch Area (sq ft)", min_value=0, value=0, step=10)
            mas_vnr_area = st.number_input("Masonry Veneer Area (sq ft)", min_value=0, value=0, step=10)
        with col2:
            screen_porch = st.number_input("Screen Porch Area (sq ft)", min_value=0, value=0, step=10)
            misc_val = st.number_input("Misc. Feature Value ($)", min_value=0, value=0, step=100)
        with col3:
            three_season_porch = st.number_input("Three-Season Porch Area (sq ft)", min_value=0, value=0, step=10)

    # ---------------- Predict Button ----------------
    st.markdown("<br>", unsafe_allow_html=True)
    submitted = st.form_submit_button(" Predict Price", use_container_width=True)

# ============================================================
# SECTION 8: HANDLE PREDICTION (runs after the form is submitted)
# ============================================================
if submitted:
    # Collect every form value into one dictionary for validation and encoding.
    user_data = {
        "ms_zoning": ms_zoning, "neighborhood": neighborhood, "bldg_type": bldg_type,
        "house_style": house_style, "year_built": year_built, "year_sold": year_sold,
        "year_remod": year_remod, "mo_sold": mo_sold, "lot_area": lot_area,
        "lot_frontage": lot_frontage, "gr_liv_area": gr_liv_area, "total_bsmt_sf": total_bsmt_sf,
        "first_flr_sf": first_flr_sf, "second_flr_sf": second_flr_sf, "bedrooms": bedrooms,
        "total_rooms": total_rooms, "full_bath": full_bath, "half_bath": half_bath,
        "bsmt_full_bath": bsmt_full_bath, "bsmt_half_bath": bsmt_half_bath,
        "fireplaces": fireplaces, "central_air": central_air, "kitchen_qual": kitchen_qual,
        "exter_qual": exter_qual, "bsmt_qual": bsmt_qual, "garage_cars": garage_cars,
        "garage_type": garage_type, "garage_area": garage_area, "wood_deck_sf": wood_deck_sf,
        "has_pool": has_pool, "open_porch_sf": open_porch_sf, "overall_qual": overall_qual,
        "overall_cond": overall_cond, "foundation": foundation, "sale_type": sale_type,
        "sale_condition": sale_condition, "enclosed_porch": enclosed_porch,
        "mas_vnr_area": mas_vnr_area, "screen_porch": screen_porch, "misc_val": misc_val,
        "three_season_porch": three_season_porch,
    }

    # ---- Step 1: Validate inputs ----
    validation_errors = validate_inputs(user_data)

    if validation_errors:
        st.error("Please fix the following issues before predicting:")
        for err in validation_errors:
            st.markdown(f"- {err}")
    else:
        # ---- Step 2: Build the model-ready feature row ----
        input_df = build_feature_row(user_data)

        # ---- Step 3: Predict ----
        with st.spinner("Calculating estimated price..."):
            predicted_price = model.predict(input_df)[0]

        # ---- Step 4: Display the result in a styled card ----
        price_per_sqft = predicted_price / gr_liv_area if gr_liv_area > 0 else 0

        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-label">Estimated Sale Price</div>
                <div class="result-price">{format_currency(predicted_price)}</div>
                <div style="opacity:0.85;">≈ {format_currency(price_per_sqft)} per sq ft</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("<br>", unsafe_allow_html=True)

        # ---- Step 5: Show a quick summary of the key inputs used ----
        with st.expander(" View Prediction Details"):
            summary_col1, summary_col2 = st.columns(2)
            with summary_col1:
                st.write("**Neighborhood:**", neighborhood)
                st.write("**Overall Quality:**", f"{overall_qual}/10")
                st.write("**Living Area:**", f"{gr_liv_area} sq ft")
                st.write("**Year Built:**", year_built)
            with summary_col2:
                st.write("**Bedrooms:**", bedrooms)
                st.write("**Bathrooms:**", full_bath + 0.5 * half_bath)
                st.write("**Garage Capacity:**", f"{garage_cars} cars")
                st.write("**Total Basement Area:**", f"{total_bsmt_sf} sq ft")

# ============================================================
# SECTION 9: FOOTER
# ============================================================
st.markdown(
    '<div class="footer-note">Built with Streamlit • Model trained on the Kaggle House Prices dataset</div>',
    unsafe_allow_html=True,
)
