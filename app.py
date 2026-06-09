import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------

st.set_page_config(
    page_title="K-Means Clustering",
    layout="wide"
)

# --------------------------------------------------
# DRACULA THEME CSS
# --------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fira+Code:wght@400;600&family=Josefin+Sans:wght@300;600;700&display=swap');

:root {
    --bg:         #282a36;
    --bg-dark:    #1e1f2b;
    --bg-darker:  #191a24;
    --current:    #44475a;
    --fg:         #f8f8f2;
    --comment:    #6272a4;
    --cyan:       #8be9fd;
    --green:      #50fa7b;
    --orange:     #ffb86c;
    --pink:       #ff79c6;
    --purple:     #bd93f9;
    --red:        #ff5555;
    --yellow:     #f1fa8c;
}

/* ── Global background & text ── */
html, body,
[data-testid="stAppViewContainer"],
[data-testid="stApp"],
[data-testid="stMain"],
[data-testid="stMainBlockContainer"],
.main, .block-container {
    background-color: var(--bg) !important;
    color: var(--fg) !important;
    font-family: 'Josefin Sans', sans-serif !important;
    font-size: 16px;
}

/* ── Subtle purple top glow ── */
[data-testid="stAppViewContainer"]::before {
    content: "";
    position: fixed;
    top: 0; left: 0; right: 0;
    height: 200px;
    background: radial-gradient(ellipse 70% 100% at 50% 0%,
        rgba(189,147,249,0.12) 0%, transparent 100%);
    pointer-events: none;
    z-index: 0;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background-color: var(--bg-darker) !important;
    border-right: 1px solid var(--current) !important;
}

/* ── Main title ── */
h1 {
    font-family: 'Josefin Sans', sans-serif !important;
    font-weight: 700 !important;
    font-size: 2.8rem !important;
    color: var(--purple) !important;
    letter-spacing: 0.05em;
    text-shadow: 0 0 35px rgba(189,147,249,0.45), 0 2px 0 #000;
    border-bottom: 2px solid var(--current);
    padding-bottom: 0.5rem;
    margin-bottom: 1.5rem !important;
}

/* ── Section headers ── */
h2 {
    font-family: 'Josefin Sans', sans-serif !important;
    font-weight: 600 !important;
    color: var(--cyan) !important;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    font-size: 0.95rem !important;
    margin-top: 2rem !important;
    margin-bottom: 0.6rem !important;
    padding: 0 !important;
    border: none !important;
    background: none !important;
}

h3, h4, h5, h6 {
    font-family: 'Josefin Sans', sans-serif !important;
    color: var(--fg) !important;
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #6e40c9 0%, var(--purple) 100%) !important;
    color: var(--bg-darker) !important;
    font-family: 'Josefin Sans', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.9rem !important;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    border: none !important;
    border-radius: 6px !important;
    padding: 0.5rem 1.8rem !important;
    transition: all 0.2s ease !important;
    box-shadow: 0 3px 14px rgba(189,147,249,0.35) !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, var(--purple) 0%, var(--pink) 100%) !important;
    box-shadow: 0 5px 22px rgba(255,121,198,0.45) !important;
    transform: translateY(-1px) !important;
    color: var(--bg-darker) !important;
}

/* ── Download button ── */
.stDownloadButton > button {
    background: transparent !important;
    border: 1px solid var(--green) !important;
    color: var(--green) !important;
    font-family: 'Josefin Sans', sans-serif !important;
    font-weight: 600 !important;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    border-radius: 6px !important;
    transition: all 0.2s ease !important;
}
.stDownloadButton > button:hover {
    background: var(--green) !important;
    color: var(--bg-darker) !important;
}

/* ── Select boxes & multiselect ── */
.stSelectbox > div > div,
.stMultiSelect > div > div {
    background-color: var(--bg-dark) !important;
    border: 1px solid var(--current) !important;
    border-radius: 6px !important;
    color: var(--fg) !important;
}
.stMultiSelect span[data-baseweb="tag"] {
    background-color: var(--purple) !important;
    color: var(--bg-darker) !important;
    font-weight: 600 !important;
}

/* ── Sliders ── */
.stSlider [data-baseweb="slider"] div[role="slider"] {
    background-color: var(--purple) !important;
    border-color: var(--pink) !important;
}
.stSlider [data-testid="stSliderTrackFill"] {
    background: linear-gradient(90deg, var(--purple), var(--pink)) !important;
}

/* ── Checkboxes ── */
.stCheckbox > label > div:first-child {
    border-color: var(--purple) !important;
}
.stCheckbox > label > div:first-child[aria-checked="true"] {
    background-color: var(--purple) !important;
}

/* ── File uploader ── */
[data-testid="stFileUploader"] {
    background-color: var(--bg-dark) !important;
    border: 1px dashed var(--current) !important;
    border-radius: 6px !important;
    padding: 0.8rem !important;
}

/* ── DataFrames — outer border only ── */
[data-testid="stDataFrame"] {
    border: 1px solid var(--current) !important;
    border-radius: 6px !important;
    overflow: hidden;
}

/* ── Alert boxes ── */
.stAlert { border-radius: 6px !important; }
[data-testid="stAlert"][data-type="success"] {
    background-color: rgba(80,250,123,0.1) !important;
    border-left: 3px solid var(--green) !important;
    color: var(--green) !important;
}
[data-testid="stAlert"][data-type="info"] {
    background-color: rgba(139,233,253,0.1) !important;
    border-left: 3px solid var(--cyan) !important;
    color: var(--cyan) !important;
}
[data-testid="stAlert"][data-type="warning"] {
    background-color: rgba(255,184,108,0.1) !important;
    border-left: 3px solid var(--orange) !important;
    color: var(--orange) !important;
}

/* ── Paragraph & markdown text ── */
p, .stMarkdown p, [data-testid="stText"] {
    font-family: 'Josefin Sans', sans-serif !important;
    color: var(--fg) !important;
    line-height: 1.7;
}

/* ── Bold inside markdown ── */
strong { color: var(--yellow) !important; }

/* ── Inline code ── */
code {
    font-family: 'Fira Code', monospace !important;
    background-color: var(--current) !important;
    color: var(--cyan) !important;
    padding: 1px 5px;
    border-radius: 3px;
    font-size: 0.88em;
}

/* ── Labels ── */
label, .stSelectbox label, .stMultiSelect label,
.stSlider label, .stCheckbox label {
    color: var(--comment) !important;
    font-family: 'Josefin Sans', sans-serif !important;
    font-size: 0.88rem !important;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}

/* ── Horizontal rule ── */
hr { border-color: var(--current) !important; opacity: 0.6; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: var(--bg-darker); }
::-webkit-scrollbar-thumb { background: var(--current); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--purple); }
</style>

<div style="display:flex;align-items:center;gap:0.8rem;margin-bottom:0.3rem;">
    <span style="font-size:1.8rem;">🧛</span>
    <span style="
        font-family:'Fira Code',monospace;
        font-size:0.68rem;
        letter-spacing:0.25em;
        text-transform:uppercase;
        color:#6272a4;
    ">// unsupervised learning — bite-sized clusters</span>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# FOLDER PATHS
# --------------------------------------------------

BASE        = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(BASE, "data")
RAW_DIR     = os.path.join(DATA_DIR, "raw")
CLEANED_DIR = os.path.join(DATA_DIR, "cleaned")
MODEL_DIR   = os.path.join(BASE, "models")

os.makedirs(DATA_DIR,    exist_ok=True)
os.makedirs(RAW_DIR,     exist_ok=True)
os.makedirs(CLEANED_DIR, exist_ok=True)
os.makedirs(MODEL_DIR,   exist_ok=True)


# --------------------------------------------------
# DATASET SECTION
# --------------------------------------------------

st.title("K-Means Clustering App")
st.header("1. Dataset Selection")

df = None

dataset_files = [f for f in os.listdir(RAW_DIR) if f.endswith(".csv")]

if dataset_files:

    selected_dataset = st.selectbox(
        "Choose Existing Dataset",
        dataset_files
    )

    dataset_path = os.path.join(RAW_DIR, selected_dataset)
    df = pd.read_csv(dataset_path)

uploaded_file = st.file_uploader(
    "Or Upload CSV File",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    uploaded_path = os.path.join(RAW_DIR, "uploaded_dataset.csv")
    df.to_csv(uploaded_path, index=False)

    st.success("Dataset uploaded and saved in data/raw/")


# --------------------------------------------------
# DATA PREVIEW
# --------------------------------------------------

if df is not None:

    st.header("2. Dataset Preview")

    st.dataframe(df.head(), use_container_width=True)

    st.markdown(
        f"**Shape:** `{df.shape[0]} rows × {df.shape[1]} cols`"
    )

    st.markdown(
        "**Columns:** " + " · ".join([f"`{c}`" for c in df.columns])
    )


    # --------------------------------------------------
    # FEATURE SELECTION
    # --------------------------------------------------

    st.header("3. Select Numerical Features")

    numeric_columns = df.select_dtypes(include=np.number).columns.tolist()

    selected_features = st.multiselect(
        "Choose Features",
        numeric_columns,
        default=numeric_columns[:2]
    )

    if len(selected_features) >= 2:

        X = df[selected_features]


        # --------------------------------------------------
        # PREPROCESSING
        # --------------------------------------------------

        st.header("4. Preprocessing")

        scaling = st.checkbox("Apply Feature Scaling", value=True)

        if scaling:
            scaler   = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            st.success("Scaling Applied Successfully")
        else:
            X_scaled = X.values
            st.info("Scaling Not Applied")


        # --------------------------------------------------
        # MODEL PARAMETERS
        # --------------------------------------------------

        st.header("5. Apply K-Means Algorithm")

        n_clusters = st.slider(
            "Select Number of Clusters",
            min_value=2,
            max_value=10,
            value=3
        )

        if st.button("Run K-Means"):

            model    = KMeans(n_clusters=n_clusters, random_state=42)
            clusters = model.fit_predict(X_scaled)
            df["Cluster"] = clusters


            # --------------------------------------------------
            # RESULTS
            # --------------------------------------------------

            st.header("6. Results")

            st.markdown("**Clustered Dataset**")
            st.dataframe(df.head(), use_container_width=True)

            st.markdown("**Cluster Centers**")
            centers_df = pd.DataFrame(
                model.cluster_centers_,
                columns=selected_features
            )
            centers_df.index.name = "Cluster"
            st.dataframe(centers_df, use_container_width=True)


            # --------------------------------------------------
            # VISUALIZATION  — Dracula palette
            # --------------------------------------------------

            st.header("7. Visualization")

            DRACULA_PALETTE = [
                "#bd93f9",  # purple
                "#ff79c6",  # pink
                "#50fa7b",  # green
                "#8be9fd",  # cyan
                "#ffb86c",  # orange
                "#f1fa8c",  # yellow
                "#ff5555",  # red
                "#6272a4",  # comment
                "#caa9fa",  # light purple
                "#80ffbd",  # light green
            ]

            fig, ax = plt.subplots(figsize=(9, 5))
            fig.patch.set_facecolor("#1e1f2b")
            ax.set_facecolor("#282a36")

            point_colors = [
                DRACULA_PALETTE[c % len(DRACULA_PALETTE)]
                for c in clusters
            ]

            ax.scatter(
                X_scaled[:, 0],
                X_scaled[:, 1],
                c=point_colors,
                alpha=0.85,
                edgecolors=(0, 0, 0, 0.3),
                linewidths=0.4,
                s=55,
                zorder=2
            )

            ax.scatter(
                model.cluster_centers_[:, 0],
                model.cluster_centers_[:, 1],
                marker="X",
                s=320,
                c="#f1fa8c",
                edgecolors="#f8f8f2",
                linewidths=1.2,
                zorder=3,
                label="Centroids"
            )

            ax.set_xlabel(selected_features[0], color="#f8f8f2", fontsize=11)
            ax.set_ylabel(selected_features[1], color="#f8f8f2", fontsize=11)
            ax.set_title(
                "K-Means Clustering",
                color="#bd93f9",
                fontsize=14,
                fontweight="bold",
                pad=12
            )

            ax.tick_params(colors="#6272a4")
            for spine in ax.spines.values():
                spine.set_edgecolor("#44475a")

            ax.legend(
                facecolor="#1e1f2b",
                edgecolor="#44475a",
                labelcolor="#f8f8f2",
                fontsize=10
            )

            ax.grid(
                color="#44475a",
                linestyle="--",
                linewidth=0.4,
                alpha=0.6
            )

            st.pyplot(fig)


            # --------------------------------------------------
            # SAVE CLEANED DATA
            # --------------------------------------------------

            cleaned_path = os.path.join(CLEANED_DIR, "cleaned_dataset.csv")
            df.to_csv(cleaned_path, index=False)
            st.success("Cleaned dataset saved in data/cleaned/")


            # --------------------------------------------------
            # CONCLUSION
            # --------------------------------------------------

            st.header("8. Conclusion")

            st.markdown(
                f"K-Means clustering successfully created **{n_clusters} clusters**."
            )

            st.markdown(
                "Data points were grouped based on similarity."
            )


            # --------------------------------------------------
            # SAVE MODEL
            # --------------------------------------------------

            st.header("9. Save Model")

            model_path = os.path.join(MODEL_DIR, "kmeans_model.pkl")
            joblib.dump(model, model_path)
            st.success("Model Saved Successfully!")

            with open(model_path, "rb") as file:
                st.download_button(
                    label="Download Model",
                    data=file,
                    file_name="kmeans_model.pkl",
                    mime="application/octet-stream"
                )

    else:

        st.warning("Please select at least 2 numerical features.")