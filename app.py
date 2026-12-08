from pathlib import Path
import hashlib
import io
import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

from PIL import Image, ImageOps


# =========================================================
# 1. PROJECT PATHS
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

# Soil
SOIL_DIR = BASE_DIR / "soil"
DATA_DIR = SOIL_DIR / "data"
PROCESSED_DIR = SOIL_DIR / "processed_soil_data"
MODEL_DIR = SOIL_DIR / "saved_model"

KMEANS_PATH = MODEL_DIR / "final_kmeans.pkl"
PREPROCESSING_PATH = MODEL_DIR / "preprocessing_bundle.pkl"
SOIL_BUNDLE_PATH = MODEL_DIR / "soil_model_bundle.pkl"

CLUSTERED_DATA_PATH = MODEL_DIR / "topsoil_clustered.csv"
TEST_DATA_PATH = PROCESSED_DIR / "topsoil_test_final.csv"

# Leaf Disease
LEAF_DIR = BASE_DIR / "leaf_disease"
LEAF_MODEL_PATH = LEAF_DIR / "best_plantdoc_final_tune.keras"

# The advice file is looked up by its preferred name first. If it is not
# found, the app accepts a single file matching "disease_advice*.json"
# (for example "disease_advice (2) (2).json"). Renaming the file to
# "disease_advice.json" is recommended.
LEAF_ADVICE_FILENAME = "disease_advice.json"
LEAF_ADVICE_GLOB = "disease_advice*.json"

# Optional file with the class order saved at training time. If one of
# these files exists in the leaf_disease folder, it is used instead of
# the manual LEAF_CLASS_NAMES list below.
LEAF_CLASS_NAMES_FILES = ["class_names.json", "class_indices.json"]

LEAF_IMAGE_SIZE = (224, 224)
LEAF_TOP_K = 3

# Treatment ID used by the JSON for generic plant labels
# (for example "Apple leaf") that are not confirmed diseases.
UNSPECIFIED_TREATMENT_ID = "unspecified_leaf_condition"

# Fruit Ripeness
FRUIT_DIR = BASE_DIR / "fruit-ripeness-yolo"
FRUIT_MODEL_PATH = FRUIT_DIR / "best.pt"


# =========================================================
# 2. SOIL MODEL CONFIGURATION
# =========================================================

SOIL_FEATURES = [
    "aluminium_extractable",
    "calcium_extractable",
    "carbon_organic",
    "copper_extractable",
    "iron_extractable",
    "magnesium_extractable",
    "manganese_extractable",
    "nitrogen_total",
    "ph",
    "potassium_extractable",
]

FEATURE_LABELS = {
    "aluminium_extractable": "Extractable Aluminium",
    "calcium_extractable": "Extractable Calcium",
    "carbon_organic": "Organic Carbon",
    "copper_extractable": "Extractable Copper",
    "iron_extractable": "Extractable Iron",
    "magnesium_extractable": "Extractable Magnesium",
    "manganese_extractable": "Extractable Manganese",
    "nitrogen_total": "Total Nitrogen",
    "ph": "Soil pH",
    "potassium_extractable": "Extractable Potassium",
}

COMPARISON_FEATURES = [
    "ph",
    "carbon_organic",
    "calcium_extractable",
    "aluminium_extractable",
    "nitrogen_total",
    "magnesium_extractable",
]

LOG1P_DEFAULT_COLUMNS = [
    "calcium_extractable",
    "potassium_extractable",
    "nitrogen_total",
    "magnesium_extractable",
    "carbon_organic",
]


# =========================================================
# 3. LEAF DISEASE CLASS NAMES
# =========================================================

# The order must match the output order used during training.
#
# STATUS: NOT YET VERIFIED against the training notebook.
# This list is in Python's case-sensitive alphabetical order, which is
# the default class order of Keras image_dataset_from_directory and
# flow_from_directory, so it is plausible, but that is not proof.
# To remove any doubt, save the class order printed during training
# as leaf_disease/class_names.json (a JSON list in index order, or a
# {"class name": index} dictionary). The app will then use that file.

LEAF_CLASS_NAMES = [
    "Apple Scab Leaf",
    "Apple leaf",
    "Apple rust leaf",
    "Bell_pepper leaf",
    "Bell_pepper leaf spot",
    "Blueberry leaf",
    "Cherry leaf",
    "Corn Gray leaf spot",
    "Corn leaf blight",
    "Corn rust leaf",
    "Peach leaf",
    "Potato leaf early blight",
    "Potato leaf late blight",
    "Raspberry leaf",
    "Soyabean leaf",
    "Squash Powdery mildew leaf",
    "Strawberry leaf",
    "Tomato Early blight leaf",
    "Tomato Septoria leaf spot",
    "Tomato leaf",
    "Tomato leaf bacterial spot",
    "Tomato leaf late blight",
    "Tomato leaf mosaic virus",
    "Tomato leaf yellow virus",
    "Tomato mold leaf",
    "grape leaf",
    "grape leaf black rot"
]


# =========================================================
# 4. FRUIT RIPENESS CONFIGURATION
# =========================================================

CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.5
FRUIT_IMAGE_SIZE = 640
MAX_DETECTIONS = 300

STAGES = [
    "semi_ripe",
    "unripe",
    "overripe",
    "ripe",
    "green",
    "dry",
    "Late_growth",
    "Pre_growth",
    "Young",
    "Growing",
]

STAGE_INFO = {
    "Young": (
        "Not ready",
        0,
        "Very young fruit - too early to harvest",
    ),
    "Pre_growth": (
        "Not ready",
        10,
        "Early growth stage - too early to harvest",
    ),
    "Growing": (
        "Not ready",
        20,
        "Still growing - do not harvest yet",
    ),
    "green": (
        "Not ready",
        20,
        "Still green - do not harvest yet",
    ),
    "unripe": (
        "Not ready",
        25,
        "Unripe - do not harvest yet",
    ),
    "Late_growth": (
        "Almost ready",
        60,
        "Late growth stage - getting close, check again soon",
    ),
    "semi_ripe": (
        "Almost ready",
        60,
        "Almost ripe - check again soon",
    ),
    "ripe": (
        "Ready to harvest",
        100,
        "Ripe - harvest now",
    ),
    "overripe": (
        "Past ideal time",
        100,
        "Overripe - harvest immediately",
    ),
    "dry": (
        "Past ideal time",
        100,
        "Dried out - past the ideal harvest time",
    ),
}

READY_STAGES = {"ripe", "overripe", "dry"}


# =========================================================
# 5. STREAMLIT PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="AgriSense AI",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# =========================================================
# 6. PROFESSIONAL NAVY BLUE THEME
# =========================================================

st.markdown(
    """
    <style>

    .stApp {
        background-color: #EAF0F7;
        color: #19324D;
    }

    [data-testid="stAppViewContainer"] {
        background-color: #EAF0F7;
    }

    [data-testid="stHeader"] {
        background-color: #102B4E;
    }

    .block-container {
        max-width: 1250px;
        padding-top: 2.5rem;
        padding-bottom: 3rem;
    }

    h1 {
        color: #102B4E !important;
        font-weight: 800 !important;
        letter-spacing: -0.7px;
    }

    h2, h3 {
        color: #153B60 !important;
        font-weight: 700 !important;
    }

    h4, h5, h6 {
        color: #24517A !important;
    }

    p, li {
        color: #435B73;
    }

    label {
        color: #193B5A !important;
        font-weight: 550 !important;
    }

    /* Navigation and general buttons */

    div.stButton > button {
        background-color: #173B60 !important;
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
        border: 1px solid #244F76 !important;
        border-radius: 12px !important;
        min-height: 48px;
        font-size: 15px !important;
        font-weight: 650 !important;
        transition: all 0.25s ease;
        box-shadow: 0 3px 8px rgba(16,43,78,0.10);
    }

    div.stButton > button p,
    div.stButton > button span,
    div.stButton > button div {
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
    }

    div.stButton > button:hover {
        background-color: #28669B !important;
        border-color: #28669B !important;
        color: #FFFFFF !important;
        transform: translateY(-2px);
    }

    div.stButton > button:hover p,
    div.stButton > button:hover span,
    div.stButton > button:hover div {
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
    }

    /* Primary buttons */

    div.stButton > button[kind="primary"] {
        background-color: #1769AA !important;
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
        border: 1px solid #1769AA !important;
        border-radius: 12px !important;
        min-height: 52px;
        font-size: 16px !important;
        font-weight: 700 !important;
        box-shadow: 0 4px 12px rgba(23,105,170,0.20);
    }

    div.stButton > button[kind="primary"]:hover {
        background-color: #0E528B !important;
        border-color: #0E528B !important;
    }

    /* Number inputs */

    div[data-baseweb="input"] {
        background-color: #FFFFFF !important;
        border: 1px solid #CED9E5 !important;
        border-radius: 9px !important;
    }

    div[data-baseweb="input"]:focus-within {
        border-color: #2878B8 !important;
        box-shadow: 0 0 0 2px rgba(40,120,184,0.12);
    }

    div[data-baseweb="input"] input {
        color: #19324D !important;
        background-color: #FFFFFF !important;
    }

    /* Select boxes */

    div[data-baseweb="select"] {
        background-color: #FFFFFF !important;
        border-radius: 9px !important;
    }

    div[data-baseweb="select"] > div {
        border-color: #CED9E5 !important;
        color: #19324D !important;
    }

    /* Metric cards */

    div[data-testid="stMetric"] {
        background-color: #FFFFFF !important;
        padding: 18px !important;
        border: 1px solid #DCE5EF !important;
        border-radius: 13px !important;
        box-shadow: 0 3px 10px rgba(16,43,78,0.05);
    }

    div[data-testid="stMetricLabel"] {
        color: #61758A !important;
        font-weight: 600 !important;
    }

    div[data-testid="stMetricValue"] {
        color: #153F66 !important;
        font-weight: 750 !important;
    }

    .profile-name {
        color: #1769AA;
        font-size: 1.65rem;
        font-weight: 750;
        margin-bottom: 0.7rem;
    }

    /* Expanders */

    div[data-testid="stExpander"] {
        background-color: #FFFFFF !important;
        border: 1px solid #DCE5EF !important;
        border-radius: 12px !important;
        overflow: hidden;
    }

    div[data-testid="stExpander"] summary {
        color: #153F66 !important;
        font-weight: 650 !important;
    }

    /* Data tables */

    div[data-testid="stDataFrame"] {
        border: 1px solid #DCE5EF;
        border-radius: 10px;
        overflow: hidden;
    }

    /* File uploader */

    [data-testid="stFileUploader"] {
        background-color: #FFFFFF;
        border: 1px dashed #9BB5CC;
        border-radius: 12px;
        padding: 15px;
    }

    [data-testid="stFileUploader"] button {
        background-color: #173B60 !important;
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
        border-radius: 8px !important;
    }

    [data-testid="stFileUploader"] button span {
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
    }

    div[data-testid="stAlert"] {
        border-radius: 10px;
    }

    hr {
        border-color: #D3DFEA !important;
    }

    footer {
        visibility: hidden;
    }

    ::-webkit-scrollbar {
        width: 9px;
    }

    ::-webkit-scrollbar-track {
        background: #EAF0F7;
    }

    ::-webkit-scrollbar-thumb {
        background: #9BB2C8;
        border-radius: 10px;
    }

    ::-webkit-scrollbar-thumb:hover {
        background: #547A9D;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 7. SESSION STATE
# =========================================================

DEFAULT_SESSION_VALUES = {
    "active_module": "Home",
    "loaded_sample_id": None,
    "expected_cluster": None,
    "loaded_sample_values": None,
    "leaf_predictions": None,
    "leaf_image_name": None,
    "fruit_result": None,
    "fruit_image_name": None,
}

for key, value in DEFAULT_SESSION_VALUES.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =========================================================
# 8. GENERAL HELPER FUNCTIONS
# =========================================================

def normalize_sample_id(value):

    if pd.isna(value):
        return None

    value = str(value).strip()

    if value.endswith(".0"):
        value = value[:-2]

    return value


# NOTE: this is the ONLY general-purpose normalize_key(). It is used by
# the soil helpers (get_dict_value, map_feature_name_to_raw). It keeps
# underscores, which the soil feature names depend on. Leaf class labels
# use their own function, normalize_leaf_label(), in section 15.

def normalize_key(value):

    return (
        str(value)
        .strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
    )


def get_dict_value(dictionary, possible_keys, default=None):

    if not isinstance(dictionary, dict):
        return default

    normalized_dictionary = {
        normalize_key(key): value
        for key, value in dictionary.items()
    }

    for key in possible_keys:

        normalized_key = normalize_key(key)

        if normalized_key in normalized_dictionary:
            return normalized_dictionary[normalized_key]

    return default


def format_number(value, decimals=3):

    try:
        return f"{float(value):.{decimals}f}"

    except (TypeError, ValueError):
        return "N/A"


def map_feature_name_to_raw(feature_name):

    normalized = normalize_key(feature_name)

    aliases = {
        "aluminium": "aluminium_extractable",
        "calcium": "calcium_extractable",
        "carbon": "carbon_organic",
        "copper": "copper_extractable",
        "iron": "iron_extractable",
        "magnesium": "magnesium_extractable",
        "manganese": "manganese_extractable",
        "nitrogen": "nitrogen_total",
        "potassium": "potassium_extractable",
        "soil_ph": "ph",
    }

    if normalized in SOIL_FEATURES:
        return normalized

    return aliases.get(normalized, normalized)


def to_display_list(value):

    if value is None:
        return []

    if isinstance(value, str):
        return [value]

    if isinstance(value, (list, tuple, set, np.ndarray)):
        return [str(item) for item in value]

    return [str(value)]


def get_profile_for_cluster(profiles, cluster_number):

    if not isinstance(profiles, dict):
        return {}

    if cluster_number in profiles:
        return profiles[cluster_number]

    if str(cluster_number) in profiles:
        return profiles[str(cluster_number)]

    for key, value in profiles.items():

        try:
            if int(key) == int(cluster_number):
                return value

        except (TypeError, ValueError):
            continue

    return {}


# =========================================================
# 9. SOIL MODEL LOADING
# =========================================================

@st.cache_resource
def load_soil_models():

    required_files = [
        KMEANS_PATH,
        PREPROCESSING_PATH,
        SOIL_BUNDLE_PATH,
    ]

    missing_files = [
        str(path)
        for path in required_files
        if not path.exists()
    ]

    if missing_files:
        raise FileNotFoundError(
            "Missing model files:\n"
            + "\n".join(missing_files)
        )

    final_kmeans = joblib.load(KMEANS_PATH)

    preprocessing_bundle = joblib.load(
        PREPROCESSING_PATH
    )

    soil_bundle = joblib.load(
        SOIL_BUNDLE_PATH
    )

    return final_kmeans, preprocessing_bundle, soil_bundle


# =========================================================
# 10. SOIL TEST SAMPLES
# =========================================================

@st.cache_data
def load_test_samples():

    if not TEST_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Test data file not found: {TEST_DATA_PATH}"
        )

    if not CLUSTERED_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Clustered data file not found: {CLUSTERED_DATA_PATH}"
        )

    test_df = pd.read_csv(TEST_DATA_PATH)

    clustered_df = pd.read_csv(CLUSTERED_DATA_PATH)

    required_columns = ["Sample_ID", "Cluster"] + SOIL_FEATURES

    missing_columns = [
        column
        for column in required_columns
        if column not in clustered_df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Missing columns in topsoil_clustered.csv: "
            + ", ".join(missing_columns)
        )

    if "Sample_ID" not in test_df.columns:
        raise ValueError(
            "Sample_ID column is missing from topsoil_test_final.csv."
        )

    test_ids = (
        test_df["Sample_ID"]
        .apply(normalize_sample_id)
        .dropna()
        .unique()
    )

    clustered_df = clustered_df.copy()

    clustered_df["Sample_ID_normalized"] = (
        clustered_df["Sample_ID"].apply(normalize_sample_id)
    )

    clustered_df = clustered_df.drop_duplicates(
        subset="Sample_ID_normalized"
    )

    test_samples = clustered_df[
        clustered_df["Sample_ID_normalized"].isin(test_ids)
    ].copy()

    if test_samples.empty:
        raise ValueError(
            "No matching Sample_ID values were found between "
            "the test and clustered CSV files."
        )

    return test_samples, clustered_df


# =========================================================
# 11. SOIL PREPROCESSING
# =========================================================

def find_scaler(preprocessing_bundle):

    if hasattr(preprocessing_bundle, "transform"):
        return preprocessing_bundle

    if isinstance(preprocessing_bundle, dict):

        preferred_keys = [
            "scaler",
            "robust_scaler",
            "standard_scaler",
            "preprocessor",
        ]

        for key in preferred_keys:

            candidate = get_dict_value(
                preprocessing_bundle,
                [key],
            )

            if hasattr(candidate, "transform"):
                return candidate

        for value in preprocessing_bundle.values():

            if hasattr(value, "transform"):
                return value

    raise ValueError(
        "Could not find a scaler or preprocessing object "
        "inside preprocessing_bundle.pkl."
    )


def get_preprocessing_metadata(
    preprocessing_bundle,
    scaler,
):

    feature_columns = None
    log_columns = None

    if isinstance(preprocessing_bundle, dict):

        feature_columns = get_dict_value(
            preprocessing_bundle,
            [
                "feature_columns",
                "features",
                "selected_features",
                "input_features",
            ],
        )

        log_columns = get_dict_value(
            preprocessing_bundle,
            [
                "log1p_columns",
                "log_columns",
                "log_transformed_columns",
            ],
        )

    if feature_columns is None:
        feature_columns = getattr(
            scaler,
            "feature_names_in_",
            None,
        )

    if feature_columns is None:
        feature_columns = SOIL_FEATURES

    if log_columns is None:
        log_columns = LOG1P_DEFAULT_COLUMNS

    return list(feature_columns), list(log_columns)


def prepare_soil_input(
    input_values,
    preprocessing_bundle,
):

    scaler = find_scaler(preprocessing_bundle)

    feature_columns, log_columns = get_preprocessing_metadata(
        preprocessing_bundle,
        scaler,
    )

    raw_feature_order = [
        map_feature_name_to_raw(column)
        for column in feature_columns
    ]

    missing_features = [
        feature
        for feature in raw_feature_order
        if feature not in input_values
    ]

    if missing_features:
        raise ValueError(
            "Missing input features: "
            + ", ".join(missing_features)
        )

    input_df = pd.DataFrame(
        [[input_values[feature] for feature in raw_feature_order]],
        columns=feature_columns,
    )

    log_columns_normalized = {
        map_feature_name_to_raw(column)
        for column in log_columns
    }

    for saved_column, raw_column in zip(
        feature_columns,
        raw_feature_order,
    ):

        if raw_column in log_columns_normalized:

            value = float(input_df.iloc[0][saved_column])

            if value < 0:
                raise ValueError(
                    f"{FEATURE_LABELS.get(raw_column, raw_column)} "
                    "cannot be negative when log1p is applied."
                )

            input_df.loc[0, saved_column] = np.log1p(value)

    transformed_input = scaler.transform(input_df)

    return transformed_input


# =========================================================
# 12. SOIL PROFILE INFORMATION
# =========================================================

def get_profiles_dictionary(soil_bundle):

    return get_dict_value(
        soil_bundle,
        [
            "soil_profiles",
            "profiles",
            "SOIL_PROFILES",
        ],
        default={},
    )


def get_cluster_profile_statistics(
    clustered_df,
    cluster_number,
):

    cluster_values = pd.to_numeric(
        clustered_df["Cluster"],
        errors="coerce",
    )

    cluster_rows = clustered_df[
        cluster_values == int(cluster_number)
    ]

    if cluster_rows.empty:
        return {}

    medians = cluster_rows[SOIL_FEATURES].median(
        numeric_only=True
    )

    return medians.to_dict()


def display_measurement_comparison(
    input_values,
    cluster_medians,
):

    rows = []

    for feature in COMPARISON_FEATURES:

        your_value = input_values.get(feature)
        median_value = cluster_medians.get(feature)

        rows.append({
            "Soil Feature": FEATURE_LABELS[feature],
            "Your Measurement": (
                float(your_value)
                if your_value is not None
                else np.nan
            ),
            "Profile Median": (
                float(median_value)
                if median_value is not None
                else np.nan
            ),
        })

    comparison_df = pd.DataFrame(rows)

    st.markdown("#### Your Soil Measurements")

    st.dataframe(
        comparison_df.style.format({
            "Your Measurement": "{:.3f}",
            "Profile Median": "{:.3f}",
        }),
        use_container_width=True,
        hide_index=True,
    )


def display_analysis_results(
    predicted_cluster,
    soil_bundle,
    clustered_df,
    input_values,
):

    profiles = get_profiles_dictionary(soil_bundle)

    profile = get_profile_for_cluster(
        profiles,
        predicted_cluster,
    )

    profile_name = get_dict_value(
        profile,
        ["name", "profile_name", "title"],
        default=f"Soil Profile {predicted_cluster}",
    )

    description = get_dict_value(
        profile,
        ["description", "profile_description", "summary"],
        default="No profile description is available.",
    )

    key_characteristics = get_dict_value(
        profile,
        [
            "characteristics",
            "key_characteristics",
            "key_features",
        ],
        default=[],
    )

    important_features = get_dict_value(
        profile,
        [
            "important_features",
            "key_important_features",
            "main_features",
        ],
        default=[],
    )

    st.markdown("---")
    st.subheader("Analysis Results")

    st.markdown(
        f'<div class="profile-name">{profile_name}</div>',
        unsafe_allow_html=True,
    )

    st.write(description)

    if key_characteristics:

        st.markdown("#### Key Characteristics")

        for characteristic in to_display_list(key_characteristics):
            st.markdown(f"- {characteristic}")

    if important_features:

        st.markdown("#### Important Features")

        for feature in to_display_list(important_features):
            st.markdown(f"- {feature}")

    with st.expander(
        "Scientific & Technical Details",
        expanded=True,
    ):

        st.markdown("### Soil Profile Description")
        st.write(description)

        cluster_medians = get_cluster_profile_statistics(
            clustered_df,
            predicted_cluster,
        )

        display_measurement_comparison(
            input_values,
            cluster_medians,
        )


# =========================================================
# 13. SOIL CENTROID DISTANCE
# =========================================================

def calculate_centroid_distance(
    kmeans_model,
    transformed_input,
):

    distances = kmeans_model.transform(transformed_input)

    predicted_cluster = int(np.argmin(distances[0]))

    assigned_distance = float(
        distances[0][predicted_cluster]
    )

    return predicted_cluster, assigned_distance


def display_test_validation(
    predicted_cluster,
    assigned_distance,
):

    expected_cluster = st.session_state.expected_cluster
    loaded_sample_id = st.session_state.loaded_sample_id

    if expected_cluster is None or loaded_sample_id is None:
        return

    st.markdown("---")
    st.subheader("Test Sample Validation")

    is_match = (
        int(predicted_cluster) == int(expected_cluster)
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Sample ID", str(loaded_sample_id))

    with col2:
        st.metric("Stored Cluster", str(expected_cluster))

    with col3:
        st.metric("Predicted Cluster", str(predicted_cluster))

    if is_match:
        st.success(
            "Prediction Consistency: Match. "
            "The predicted cluster matches the previously "
            "stored K-Means assignment."
        )
    else:
        st.error(
            "Prediction Consistency: Mismatch. "
            "The new prediction differs from the stored assignment."
        )

    st.metric(
        "Distance to Assigned Centroid",
        format_number(assigned_distance, 4),
    )

    st.caption(
        "This test checks whether the preprocessing and prediction "
        "pipeline reproduces the stored K-Means assignment. "
        "It is not ground-truth accuracy because the dataset does "
        "not contain independent soil-profile labels."
    )


# =========================================================
# 14. SOIL HEALTH PAGE
# =========================================================

def soil_health_page():

    st.header("🌱 Soil Health Analysis")

    st.write(
        "Enter soil chemical measurements or load a real "
        "held-out test sample."
    )

    try:
        test_samples, clustered_df = load_test_samples()

    except Exception as error:
        st.error(f"Could not load test samples: {error}")
        return

    st.markdown("### Test with a Real Dataset Sample")

    sample_ids = sorted(
        test_samples["Sample_ID_normalized"].dropna().unique(),
        key=str,
    )

    if not sample_ids:
        st.error("No valid sample IDs were found.")
        return

    default_index = (
        sample_ids.index("11109")
        if "11109" in sample_ids
        else 0
    )

    selected_sample_id = st.selectbox(
        "Choose a Sample ID from the test set",
        options=sample_ids,
        index=default_index,
    )

    if st.button(
        "Load Test Sample",
        use_container_width=True,
    ):

        selected_rows = test_samples[
            test_samples["Sample_ID_normalized"]
            == selected_sample_id
        ]

        if selected_rows.empty:
            st.error("The selected sample could not be found.")

        else:
            selected_row = selected_rows.iloc[0]

            st.session_state.loaded_sample_id = selected_sample_id

            st.session_state.expected_cluster = int(
                selected_row["Cluster"]
            )

            st.session_state.loaded_sample_values = {
                feature: float(selected_row[feature])
                for feature in SOIL_FEATURES
            }

            for feature in SOIL_FEATURES:
                st.session_state[f"soil_{feature}"] = float(
                    selected_row[feature]
                )

            st.success(
                f"Sample {selected_sample_id} loaded successfully."
            )

            st.rerun()

    if st.session_state.loaded_sample_id is not None:
        st.info(
            f"Loaded test sample: "
            f"{st.session_state.loaded_sample_id}"
        )

    st.markdown("---")
    st.markdown("### Enter Soil Measurements")

    input_values = {}

    left_col, right_col = st.columns(2)

    for index, feature in enumerate(SOIL_FEATURES):

        target_col = left_col if index < 5 else right_col

        with target_col:

            default_value = float(
                st.session_state.get(
                    f"soil_{feature}",
                    0.0,
                )
            )

            input_values[feature] = st.number_input(
                FEATURE_LABELS[feature],
                value=default_value,
                step=0.001,
                format="%.3f",
                key=f"soil_{feature}",
            )

    if st.button(
        "Analyze Soil",
        type="primary",
        use_container_width=True,
    ):

        try:

            final_kmeans, preprocessing_bundle, soil_bundle = (
                load_soil_models()
            )

            transformed_input = prepare_soil_input(
                input_values,
                preprocessing_bundle,
            )

            predicted_cluster, assigned_distance = (
                calculate_centroid_distance(
                    final_kmeans,
                    transformed_input,
                )
            )

            display_analysis_results(
                predicted_cluster=predicted_cluster,
                soil_bundle=soil_bundle,
                clustered_df=clustered_df,
                input_values=input_values,
            )

            loaded_values = (
                st.session_state.loaded_sample_values
            )

            is_loaded_sample_unchanged = False

            if loaded_values is not None:

                is_loaded_sample_unchanged = all(
                    np.isclose(
                        float(input_values[feature]),
                        float(loaded_values[feature]),
                        rtol=1e-7,
                        atol=1e-7,
                    )
                    for feature in SOIL_FEATURES
                )

            if is_loaded_sample_unchanged:

                display_test_validation(
                    predicted_cluster,
                    assigned_distance,
                )

            else:

                st.info(
                    "The current measurements differ from the "
                    "loaded test sample. Test-sample consistency "
                    "validation is not displayed."
                )

        except Exception as error:
            st.error(
                f"An error occurred during soil analysis: {error}"
            )


# =========================================================
# 15. LEAF DISEASE MODEL, CLASS NAMES AND ADVICE JSON
# =========================================================

# Field names accepted in each treatment record. The first name in each
# list is the one used by the current JSON; the others are tolerated
# aliases. Nothing is invented: a missing field is simply not displayed.

TREATMENT_FIELD_ALIASES = {
    "disease_name": ["disease_name", "name", "title", "display_name"],
    "type": ["type", "disease_type", "category"],
    "actions": ["actions_now", "recommended_actions", "actions"],
    "avoid": ["do_not", "avoid", "what_to_avoid"],
    "expect": ["what_to_expect", "expected_outcome"],
    "applies_to": ["applies_to", "applicable_classes", "model_classes"],
}


def normalize_leaf_label(value):
    """
    Case-, underscore- and whitespace-insensitive form of a FULL model
    class label, for example "Bell_pepper leaf" -> "bell pepper leaf".

    It is used only to compare two complete labels. It is never used for
    partial or fuzzy matching, and it is kept separate from the general
    normalize_key() used by the soil module.
    """

    return " ".join(
        str(value).replace("_", " ").lower().split()
    )


def read_leaf_class_names_file(path):
    """
    Reads a class-order file saved at training time. Accepted formats:
      - a JSON list of class names in index order
      - a {"class name": index} dictionary
      - a {"0": "class name"} dictionary
    """

    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, list):
        names = [str(name) for name in data]

    elif isinstance(data, dict) and data:

        items = list(data.items())

        if all(
            isinstance(index, int) and not isinstance(index, bool)
            for _, index in items
        ):
            pairs = sorted((index, name) for name, index in items)

        elif all(str(index).isdigit() for index, _ in items):
            pairs = sorted((int(index), name) for index, name in items)

        else:
            raise ValueError(
                f"{path.name}: expected a list of class names or an "
                "index/name dictionary."
            )

        if [index for index, _ in pairs] != list(range(len(pairs))):
            raise ValueError(
                f"{path.name}: class indices must be 0, 1, 2, ... "
                "without gaps."
            )

        names = [str(name) for _, name in pairs]

    else:
        raise ValueError(
            f"{path.name}: expected a list of class names or an "
            "index/name dictionary."
        )

    if len(set(names)) != len(names):
        raise ValueError(f"{path.name}: duplicate class names found.")

    return names


@st.cache_data
def load_leaf_class_names():

    for filename in LEAF_CLASS_NAMES_FILES:

        path = LEAF_DIR / filename

        if path.exists():
            return read_leaf_class_names_file(path)

    return list(LEAF_CLASS_NAMES)


@st.cache_resource
def load_leaf_model():
    """Returns the Keras model only. Class names come from
    load_leaf_class_names()."""

    if not LEAF_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Leaf model not found: {LEAF_MODEL_PATH}"
        )

    model = tf.keras.models.load_model(
        LEAF_MODEL_PATH,
        compile=False,
    )

    class_names = load_leaf_class_names()

    if model.output_shape[-1] != len(class_names):
        raise ValueError(
            f"Model has {model.output_shape[-1]} outputs, "
            f"but {len(class_names)} class names were provided."
        )

    input_shape = model.input_shape

    if (
        isinstance(input_shape, tuple)
        and len(input_shape) == 4
        and input_shape[1] is not None
        and input_shape[2] is not None
        and (input_shape[1], input_shape[2]) != tuple(LEAF_IMAGE_SIZE)
    ):
        raise ValueError(
            f"The model expects {input_shape[1]}x{input_shape[2]} "
            f"images, but LEAF_IMAGE_SIZE is {LEAF_IMAGE_SIZE}."
        )

    return model


def find_leaf_advice_path():

    preferred_path = LEAF_DIR / LEAF_ADVICE_FILENAME

    if preferred_path.exists():
        return preferred_path

    candidates = sorted(LEAF_DIR.glob(LEAF_ADVICE_GLOB))

    if len(candidates) == 1:
        return candidates[0]

    if not candidates:
        raise FileNotFoundError(
            f"Advice JSON file not found. Expected "
            f"'{LEAF_ADVICE_FILENAME}' (or one file matching "
            f"'{LEAF_ADVICE_GLOB}') in: {LEAF_DIR}"
        )

    raise FileNotFoundError(
        "Several advice JSON files were found: "
        + ", ".join(path.name for path in candidates)
        + f". Keep one file, or name it '{LEAF_ADVICE_FILENAME}'."
    )


def resolve_leaf_treatment_id(class_to_treatment, class_name):
    """
    Maps one complete model class label to its treatment ID.

    Returns (treatment_id, match_type), where match_type is
    "exact", "normalized", "ambiguous" or None.

    1. Exact match on the label.
    2. Otherwise, a match on the full label ignoring case, underscores
       and extra spaces, accepted only if it points to ONE treatment ID.
    There is no partial or fuzzy matching.
    """

    if class_name in class_to_treatment:
        return class_to_treatment[class_name], "exact"

    target = normalize_leaf_label(class_name)

    matches = {
        treatment_id
        for name, treatment_id in class_to_treatment.items()
        if normalize_leaf_label(name) == target
    }

    if len(matches) == 1:
        return next(iter(matches)), "normalized"

    if len(matches) > 1:
        return None, "ambiguous"

    return None, None


def validate_leaf_advice(data, class_names):
    """Returns (errors, warnings). Errors block the advice display;
    warnings are informational."""

    errors = []
    warnings = []

    if not isinstance(data, dict):
        return ["The advice JSON must contain a dictionary."], warnings

    for section in ["metadata", "treatments", "class_to_treatment"]:

        if section not in data:
            errors.append(f"Missing required section '{section}'.")

        elif not isinstance(data[section], dict):
            errors.append(f"Section '{section}' must be a dictionary.")

    if errors:
        return errors, warnings

    treatments = data["treatments"]
    class_to_treatment = data["class_to_treatment"]

    if not treatments:
        errors.append("Section 'treatments' is empty.")

    if not class_to_treatment:
        errors.append("Section 'class_to_treatment' is empty.")

    if errors:
        return errors, warnings

    # Every model class must be mapped.
    for class_name in class_names:

        treatment_id, match_type = resolve_leaf_treatment_id(
            class_to_treatment,
            class_name,
        )

        if match_type is None:
            errors.append(
                f"Model class '{class_name}' has no entry in "
                "'class_to_treatment'."
            )

        elif match_type == "ambiguous":
            errors.append(
                f"Model class '{class_name}' matches several "
                "different entries in 'class_to_treatment'."
            )

        elif match_type == "normalized":
            warnings.append(
                f"Model class '{class_name}' matched its JSON entry "
                "only after ignoring case/underscores. Consider "
                "fixing the JSON key."
            )

    # Every referenced treatment ID must exist.
    for class_name, treatment_id in class_to_treatment.items():

        if treatment_id not in treatments:
            errors.append(
                f"'{class_name}' points to treatment '{treatment_id}', "
                "which does not exist in 'treatments'."
            )

    # JSON classes that the model does not have.
    model_labels = {
        normalize_leaf_label(name) for name in class_names
    }

    for class_name in class_to_treatment:

        if normalize_leaf_label(class_name) not in model_labels:
            warnings.append(
                f"JSON class '{class_name}' is not one of the "
                "model's classes."
            )

    # Treatments that no class uses.
    used_ids = set(class_to_treatment.values())

    for treatment_id in treatments:

        if treatment_id not in used_ids:
            warnings.append(
                f"Treatment '{treatment_id}' is not used by any class."
            )

    # Field checks (informational only).
    for treatment_id, record in treatments.items():

        if not isinstance(record, dict):
            errors.append(
                f"Treatment '{treatment_id}' must be a dictionary."
            )
            continue

        if treatment_id == UNSPECIFIED_TREATMENT_ID:
            required_groups = ["actions"]
        else:
            required_groups = [
                "disease_name",
                "type",
                "actions",
                "avoid",
                "expect",
            ]

        for group in required_groups:

            value = get_dict_value(
                record,
                TREATMENT_FIELD_ALIASES[group],
            )

            if value in (None, "", [], {}):
                warnings.append(
                    f"Treatment '{treatment_id}' has no "
                    f"'{TREATMENT_FIELD_ALIASES[group][0]}' field."
                )

    return errors, warnings


@st.cache_data
def load_leaf_advice():

    path = find_leaf_advice_path()

    try:
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)

    except json.JSONDecodeError as error:
        raise ValueError(
            f"'{path.name}' is not valid JSON: {error}"
        ) from error

    errors, warnings = validate_leaf_advice(
        data,
        load_leaf_class_names(),
    )

    if errors:
        raise ValueError(
            f"'{path.name}' failed validation:\n- "
            + "\n- ".join(errors)
        )

    return {
        "data": data,
        "warnings": warnings,
        "file_name": path.name,
    }


def predict_leaf_disease(image, model, class_names):

    image = image.convert("RGB")
    image = image.resize(LEAF_IMAGE_SIZE)

    # The model is expected to contain its own preprocessing layers.
    # Keep pixel values in the 0-255 range.
    # STATUS: NOT YET VERIFIED against the training notebook.

    image_array = np.asarray(
        image,
        dtype=np.float32,
    )

    image_array = np.expand_dims(
        image_array,
        axis=0,
    )

    predictions = model.predict(
        image_array,
        verbose=0,
    )[0]

    predictions = np.asarray(
        predictions,
        dtype=np.float64,
    )

    if predictions.shape[0] != len(class_names):
        raise ValueError(
            f"The model returned {predictions.shape[0]} scores, "
            f"but there are {len(class_names)} class names."
        )

    if (
        np.any(predictions < 0)
        or not np.isclose(
            np.sum(predictions),
            1.0,
            atol=1e-3,
        )
    ):
        predictions = tf.nn.softmax(predictions).numpy()

    top_indices = np.argsort(predictions)[::-1][:LEAF_TOP_K]

    results = []

    for index in top_indices:

        results.append({
            "class_name": class_names[int(index)],
            "confidence": float(predictions[index]) * 100,
        })

    return results


def is_generic_leaf_class(class_name):
    """True when the class is a generic plant label (no identified
    disease), according to the advice JSON."""

    try:
        resources = load_leaf_advice()

    except Exception:
        return False

    treatment_id, _ = resolve_leaf_treatment_id(
        resources["data"]["class_to_treatment"],
        class_name,
    )

    return treatment_id == UNSPECIFIED_TREATMENT_ID


def display_advice_field(
    advice,
    possible_keys,
    title,
):

    value = get_dict_value(
        advice,
        possible_keys,
        default=None,
    )

    if value is None:
        return

    values = to_display_list(value)

    if not values:
        return

    st.markdown(f"#### {title}")

    for item in values:
        st.markdown(f"- {item}")


def display_leaf_disease_advice(class_name):

    st.markdown("---")
    st.subheader("Disease Information & Recommendations")

    try:
        resources = load_leaf_advice()

    except Exception as error:
        st.error(
            f"Could not load the treatment information: {error}"
        )
        return

    advice_data = resources["data"]

    treatment_id, match_type = resolve_leaf_treatment_id(
        advice_data["class_to_treatment"],
        class_name,
    )

    if treatment_id is None:
        st.warning(
            f"No treatment information is available for the "
            f"predicted class '{class_name}'."
        )
        return

    advice = advice_data["treatments"].get(treatment_id)

    if not isinstance(advice, dict) or not advice:
        st.warning(
            f"The treatment record '{treatment_id}' is empty."
        )
        return

    is_generic = treatment_id == UNSPECIFIED_TREATMENT_ID

    if is_generic:

        # Generic plant label: no disease name, no disease type and no
        # specific treatment is shown.
        st.markdown("### Cause not identified")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Disease Type", "Not determined")

        with col2:
            st.metric("Predicted Model Class", class_name)

        st.info(
            "This model class is a generic plant label, not a "
            "confirmed disease. The guidance below is general "
            "diagnostic guidance only."
        )

    else:

        disease_name = get_dict_value(
            advice,
            TREATMENT_FIELD_ALIASES["disease_name"],
            default=treatment_id.replace("_", " ").title(),
        )

        disease_type = get_dict_value(
            advice,
            TREATMENT_FIELD_ALIASES["type"],
            default="Unknown",
        )

        st.markdown(f"### {disease_name}")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Disease Type", str(disease_type).capitalize())

        with col2:
            st.metric("Predicted Model Class", class_name)

    display_advice_field(
        advice,
        TREATMENT_FIELD_ALIASES["actions"],
        "Recommended Actions",
    )

    display_advice_field(
        advice,
        TREATMENT_FIELD_ALIASES["avoid"],
        "What to Avoid",
    )

    expected_result = get_dict_value(
        advice,
        TREATMENT_FIELD_ALIASES["expect"],
        default=None,
    )

    if expected_result:

        st.markdown("#### What to Expect")

        if isinstance(expected_result, str):
            st.info(expected_result)

        else:
            for item in to_display_list(expected_result):
                st.markdown(f"- {item}")

    display_advice_field(
        advice,
        TREATMENT_FIELD_ALIASES["applies_to"],
        "Applicable Model Classes",
    )

    if resources["warnings"]:

        with st.expander("Data validation notes"):

            for warning in resources["warnings"]:
                st.markdown(f"- {warning}")

    st.caption(
        "AI predictions are not confirmed diagnoses. Recommendations are "
        "general guidance. Follow locally registered product labels and "
        "consult an agricultural specialist when necessary."
    )

# =========================================================
# 16. LEAF DISEASE PAGE
# =========================================================

def leaf_disease_page():

    st.header("🍃 Leaf Disease Detection")

    st.write(
        "Upload a clear image of a plant leaf to detect its "
        "possible disease using the trained PlantDoc model."
    )

    uploaded_image = st.file_uploader(
        "Upload a leaf image",
        type=["jpg", "jpeg", "png"],
        key="leaf_image",
    )

    if uploaded_image is None:

        st.info("Please upload a leaf image to get started.")

        st.session_state.leaf_predictions = None
        st.session_state.leaf_image_name = None

        return

    try:

        image = Image.open(
            io.BytesIO(uploaded_image.getvalue())
        ).convert("RGB")

        st.image(
            image,
            caption="Uploaded Leaf Image",
            use_container_width=True,
        )

    except Exception as error:

        st.error(f"Could not open the uploaded image: {error}")
        return

    # Identify the uploaded image by name AND content, so a different
    # image with the same file name never shows an old result.
    image_key = (
        f"{uploaded_image.name}:"
        f"{hashlib.md5(uploaded_image.getvalue()).hexdigest()}"
    )

    if (
        st.session_state.leaf_image_name is not None
        and st.session_state.leaf_image_name != image_key
    ):
        st.session_state.leaf_predictions = None

    if st.button(
        "Analyze Leaf",
        type="primary",
        use_container_width=True,
        key="analyze_leaf",
    ):

        try:

            with st.spinner("Analyzing leaf image..."):

                model = load_leaf_model()
                class_names = load_leaf_class_names()

                predictions = predict_leaf_disease(
                    image,
                    model,
                    class_names,
                )

                st.session_state.leaf_predictions = predictions
                st.session_state.leaf_image_name = image_key

        except Exception as error:

            st.session_state.leaf_predictions = None

            st.error(
                f"An error occurred during leaf analysis: {error}"
            )

    predictions = st.session_state.get("leaf_predictions")

    if not predictions:
        return

    st.markdown("---")
    st.subheader("Analysis Results")

    best_prediction = predictions[0]

    st.markdown("### Most Likely Classification")
    st.markdown(f"**{best_prediction['class_name']}**")

    if is_generic_leaf_class(best_prediction["class_name"]):
        st.info(
            "This is a generic plant label, not a confirmed disease. "
            "Cause not identified."
        )

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Prediction Confidence",
            f"{best_prediction['confidence']:.2f}%",
        )

    with col2:
        st.metric(
            "Number of Classes",
            len(load_leaf_class_names()),
        )

    st.progress(
        min(
            max(best_prediction["confidence"] / 100, 0.0),
            1.0,
        )
    )

    st.markdown("### Top Predictions")

    prediction_df = pd.DataFrame(predictions)

    prediction_df["confidence"] = prediction_df[
        "confidence"
    ].map(lambda value: f"{value:.2f}%")

    prediction_df.columns = [
        "Predicted Class",
        "Confidence",
    ]

    st.dataframe(
        prediction_df,
        use_container_width=True,
        hide_index=True,
    )

    display_leaf_disease_advice(
        best_prediction["class_name"]
    )

    st.warning(
        "The model provides an AI-based prediction, not a confirmed "
        "plant diagnosis. The model has no 'healthy' class, so a "
        "healthy leaf is still assigned to one of the classes above. "
        "Check the leaf symptoms and consult an agricultural "
        "specialist when necessary."
    )


# =========================================================
# 17. FRUIT RIPENESS MODEL
# =========================================================

@st.cache_resource
def load_fruit_model():

    if not FRUIT_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Fruit model not found: {FRUIT_MODEL_PATH}"
        )

    from ultralytics import YOLO

    return YOLO(str(FRUIT_MODEL_PATH))


def split_fruit_class_name(name):

    stage = next(
        (stage for stage in STAGES if name.endswith(stage)),
        name,
    )

    fruit = (
        name[:-len(stage)-1]
        if stage != name
        else name
    )

    return fruit, stage


def ripeness_label(index):

    if index < 30:
        return "Mostly unripe - wait"

    if index < 55:
        return "Early - still developing"

    if index < 80:
        return "Approaching harvest - check again soon"

    return "Harvest-ready"


def predict_fruit(
    image,
    model,
    conf=CONF_THRESHOLD,
    iou=IOU_THRESHOLD,
    imgsz=FRUIT_IMAGE_SIZE,
    return_annotated=True,
):

    if not isinstance(image, Image.Image):
        raise TypeError("The input must be a PIL image.")

    image = ImageOps.exif_transpose(image).convert("RGB")

    result = model.predict(
        source=image,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        max_det=MAX_DETECTIONS,
        agnostic_nms=True,
        verbose=False,
    )[0]

    detections = []

    for box in result.boxes:

        class_name = result.names[int(box.cls)]

        fruit, stage = split_fruit_class_name(class_name)

        status, index, recommendation = STAGE_INFO.get(
            stage,
            ("Unknown", 0, "Unknown stage"),
        )

        x1, y1, x2, y2 = [
            round(float(value), 1)
            for value in box.xyxy[0]
        ]

        detections.append({
            "class": class_name,
            "fruit": fruit,
            "stage": stage,
            "harvest_status": status,
            "ripeness_index": index,
            "recommendation": recommendation,
            "confidence": round(float(box.conf), 4),
            "box": {
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
            },
        })

    detections.sort(
        key=lambda item: item["confidence"],
        reverse=True,
    )

    best_per_class = {}

    for detection in detections:
        best_per_class.setdefault(
            detection["class"],
            detection["confidence"],
        )

    top3 = list(best_per_class.items())[:3]

    summary = {
        "total": len(detections),
    }

    if detections:

        ready = sum(
            detection["stage"] in READY_STAGES
            for detection in detections
        )

        average_index = round(
            sum(
                detection["ripeness_index"]
                for detection in detections
            ) / len(detections),
            1,
        )

        summary.update({
            "ready_to_harvest": ready,
            "not_ready_yet": len(detections) - ready,
            "readiness_percent": round(
                ready / len(detections) * 100,
                1,
            ),
            "avg_ripeness_index": average_index,
            "crop_average_verdict": ripeness_label(
                average_index
            ),
        })

    output = {
        "label": (
            detections[0]["class"]
            if detections
            else "No fruit detected"
        ),
        "confidence": (
            detections[0]["confidence"]
            if detections
            else 0.0
        ),
        "top3": top3,
        "summary": summary,
        "detections": detections,
    }

    if return_annotated:
        output["annotated_image"] = Image.fromarray(
            result.plot()[:, :, ::-1]
        )

    return output


# =========================================================
# 18. FRUIT CONDITION PAGE
# =========================================================

def fruit_condition_page():

    st.header("🍎 Fruit Condition & Ripeness Detection")

    st.write(
        "Upload a fruit image to detect individual fruits, "
        "identify their type, and estimate their ripeness stage."
    )

    uploaded_image = st.file_uploader(
        "Upload a fruit image",
        type=["jpg", "jpeg", "png"],
        key="fruit_image",
    )

    if uploaded_image is None:

        st.info("Please upload a fruit image to get started.")

        st.session_state.fruit_result = None
        st.session_state.fruit_image_name = None

        return

    try:

        image = Image.open(
            io.BytesIO(uploaded_image.getvalue())
        )

        image = ImageOps.exif_transpose(image).convert("RGB")

        st.image(
            image,
            caption="Uploaded Fruit Image",
            use_container_width=True,
        )

    except Exception as error:

        st.error(f"Could not open the uploaded image: {error}")
        return

    if (
        st.session_state.fruit_image_name is not None
        and st.session_state.fruit_image_name != uploaded_image.name
    ):
        st.session_state.fruit_result = None

    if st.button(
        "Analyze Fruit",
        type="primary",
        use_container_width=True,
        key="analyze_fruit",
    ):

        try:

            with st.spinner("Detecting fruits and analyzing ripeness..."):

                model = load_fruit_model()

                result = predict_fruit(
                    image,
                    model=model,
                    return_annotated=True,
                )

                st.session_state.fruit_result = result
                st.session_state.fruit_image_name = uploaded_image.name

        except Exception as error:

            st.session_state.fruit_result = None

            st.error(
                f"An error occurred during fruit analysis: {error}"
            )

    result = st.session_state.get("fruit_result")

    if not result:
        return

    st.markdown("---")
    st.subheader("Analysis Results")

    if result["summary"]["total"] == 0:
        st.warning(
            "No fruit was detected. Try uploading a clearer image "
            "with fruits visible."
        )

        return

    # Annotated image

    if "annotated_image" in result:

        st.markdown("### Fruit Detection")

        st.image(
            result["annotated_image"],
            caption="Detected Fruits",
            use_container_width=True,
        )

    # Overall summary

    summary = result["summary"]

    st.markdown("### Overall Fruit Summary")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Total Fruits Detected",
            summary["total"],
        )

    with col2:
        st.metric(
            "Ready to Harvest",
            summary["ready_to_harvest"],
        )

    with col3:
        st.metric(
            "Not Ready Yet",
            summary["not_ready_yet"],
        )

    col4, col5 = st.columns(2)

    with col4:
        st.metric(
            "Harvest Readiness",
            f"{summary['readiness_percent']:.1f}%",
        )

    with col5:
        st.metric(
            "Average Ripeness Index",
            f"{summary['avg_ripeness_index']:.1f}/100",
        )

    st.progress(
        min(
            max(summary["readiness_percent"] / 100, 0.0),
            1.0,
        )
    )

    st.info(
        f"**Crop Average Verdict:** "
        f"{summary['crop_average_verdict']}"
    )

    # Top predictions

    st.markdown("### Top Detected Classes")

    top3_df = pd.DataFrame(
        result["top3"],
        columns=["Fruit Class", "Confidence"],
    )

    if not top3_df.empty:

        top3_df["Confidence"] = top3_df[
            "Confidence"
        ].map(lambda value: f"{value * 100:.2f}%")

        st.dataframe(
            top3_df,
            use_container_width=True,
            hide_index=True,
        )

    # Individual fruit details

    st.markdown("### Individual Fruit Analysis")

    detection_rows = []

    for index, detection in enumerate(
        result["detections"],
        start=1,
    ):

        detection_rows.append({
            "Fruit #": index,
            "Fruit Type": detection["fruit"],
            "Ripeness Stage": detection["stage"],
            "Harvest Status": detection["harvest_status"],
            "Ripeness Index": detection["ripeness_index"],
            "Confidence": (
                f"{detection['confidence'] * 100:.2f}%"
            ),
            "Recommendation": detection["recommendation"],
        })

    detection_df = pd.DataFrame(detection_rows)

    st.dataframe(
        detection_df,
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "The YOLO model predicts fruit classes and ripeness stages. "
        "Harvest status, ripeness index, and recommendations are "
        "generated using predefined project rules, not separate "
        "machine-learning predictions."
    )


# =========================================================
# 19. MAIN HEADER
# =========================================================

st.title("🌱 AgriSense AI")

st.markdown(
    "Smart Agricultural Analysis Powered by Machine Learning"
)

st.caption(
    "Soil Health Analysis | Leaf Disease Detection | "
    "Fruit Condition & Ripeness Detection"
)


# =========================================================
# 20. MAIN NAVIGATION
# =========================================================

st.markdown("### Choose an Analysis Module")

nav1, nav2, nav3 = st.columns(3)

with nav1:

    if st.button(
        "🌱 Soil Health",
        use_container_width=True,
    ):
        st.session_state.active_module = "Soil Health"

with nav2:

    if st.button(
        "🍃 Leaf Disease",
        use_container_width=True,
    ):
        st.session_state.active_module = "Leaf Disease"

with nav3:

    if st.button(
        "🍎 Fruit Condition",
        use_container_width=True,
    ):
        st.session_state.active_module = "Fruit Condition"

st.markdown("---")


# =========================================================
# 21. DISPLAY SELECTED MODULE
# =========================================================

if st.session_state.active_module == "Home":

    st.subheader("Welcome to AgriSense AI")

    st.write(
        "Choose one of the analysis modules above to get started."
    )

elif st.session_state.active_module == "Soil Health":

    soil_health_page()

elif st.session_state.active_module == "Leaf Disease":

    leaf_disease_page()

elif st.session_state.active_module == "Fruit Condition":

    fruit_condition_page()


# =========================================================
# 22. FOOTER
# =========================================================

st.markdown("---")

st.caption(
    "AgriSense AI | Machine Learning-Based Agricultural Analysis"
)
