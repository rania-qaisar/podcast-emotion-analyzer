
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from pathlib import Path
from sentence_transformers import SentenceTransformer

APP_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Podcast Emotion Analyzer",
    page_icon="🎙️",
    layout="wide"
)


# Load pretrained embedding model
@st.cache_resource
def load_encoder():
    return SentenceTransformer(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )


# Load trained classification model and preprocessing artifacts
@st.cache_resource
def load_artifacts(transcript_type):
    model = joblib.load(
        APP_DIR / f"emotion_model_{transcript_type}.pkl"
    )
    scaler = joblib.load(
        APP_DIR / f"scaler_{transcript_type}.pkl"
    )
    labels = joblib.load(
        APP_DIR / "label_encoder.pkl"
    )

    return model, scaler, labels


# Helper function for label columns
def clean_labels(series):
    cleaned = series.dropna().astype(str).str.strip()
    return cleaned[cleaned != ""]


# Helper function for emotion trends
def show_emotion_trends(data, label_column, title):
    trend_data = data[["start_s", label_column]].copy()

    trend_data[label_column] = (
        trend_data[label_column].fillna("").astype(str).str.strip()
    )

    trend_data = trend_data[
        trend_data[label_column] != ""
    ]

    if trend_data.empty:
        st.info(f"No valid labels available for {title.lower()}.")
        return

    trend_data["time_bin"] = (
        (trend_data["start_s"] // 300) * 5
    ).astype(int)

    trend = pd.crosstab(
        trend_data["time_bin"],
        trend_data[label_column],
        normalize="index"
    ) * 100

    st.line_chart(trend)


# Application title
st.title("🎙️ Podcast Emotion Analyzer")

st.write(
    "Upload a podcast segment CSV to predict emotions "
    "and explore emotion distributions and time trends."
)


# CSV upload
uploaded_file = st.file_uploader(
    "Upload CSV file",
    type=["csv"]
)


if uploaded_file is not None:

    try:
        df = pd.read_csv(uploaded_file)

    except Exception as e:
        st.error(f"Could not read CSV: {e}")
        st.stop()

    # Validate CSV
    if df.empty:
        st.error("The uploaded CSV is empty.")
        st.stop()

    if "start_s" not in df.columns:
        st.error("CSV must contain a 'start_s' column.")
        st.stop()

    # Select transcript column
    if "human_transcript" in df.columns:
        transcript_col = "human_transcript"
        model_type = "corrected"

    elif "transcript" in df.columns:
        transcript_col = "transcript"
        model_type = "original"

    else:
        st.error(
            "CSV must contain either 'human_transcript' "
            "or 'transcript'."
        )
        st.stop()

    # Validate timestamps
    df["start_s"] = pd.to_numeric(
        df["start_s"],
        errors="coerce"
    )

    if df["start_s"].isna().any():
        st.error(
            "'start_s' must contain valid numeric timestamps."
        )
        st.stop()

    # Validate transcript
    df[transcript_col] = (
        df[transcript_col]
        .fillna("")
        .astype(str)
    )

    if (df[transcript_col].str.strip() == "").all():
        st.error("No usable transcript text found.")
        st.stop()

    # Display validation information
    st.success(
        f"Validated {len(df)} clips. "
        f"Using '{transcript_col}' with the {model_type} model."
    )

    # Detect optional label columns
    has_human = (
        "human_label" in df.columns
        and clean_labels(df["human_label"]).size > 0
    )

    has_llm = (
        "llm_label" in df.columns
        and clean_labels(df["llm_label"]).size > 0
    )

    if has_human:
        st.info("Human emotion labels detected.")

    if has_llm:
        st.info("LLM emotion labels detected.")

    if not has_human and not has_llm:
        st.info(
            "No human_label or llm_label found. "
            "The app will display model predictions only."
        )

    # Run analysis
    if st.button("Analyze podcast", type="primary"):

        model, scaler, labels = load_artifacts(model_type)
        encoder = load_encoder()

        progress = st.progress(
            0,
            text="Generating embeddings..."
        )

        embeddings = encoder.encode(
            df[transcript_col].tolist(),
            batch_size=32,
            convert_to_numpy=True,
            show_progress_bar=False
        )

        progress.progress(
            65,
            text="Predicting emotions..."
        )

        X_scaled = scaler.transform(embeddings)

        predictions = model.predict(X_scaled)
        probabilities = model.predict_proba(X_scaled)

        # Preserve all original CSV columns
        result = df.copy()

        # Add model predictions
        result["predicted_emotion"] = (
            labels.inverse_transform(predictions)
        )

        result["confidence"] = probabilities.max(axis=1)

        progress.progress(
            100,
            text="Analysis complete!"
        )

        st.session_state["analysis_result"] = result
        st.session_state["transcript_col"] = transcript_col
        st.session_state["emotion_classes"] = list(labels.classes_)


# Display results
if "analysis_result" in st.session_state:

    result = st.session_state["analysis_result"]

    transcript_col = st.session_state["transcript_col"]

    emotion_classes = st.session_state["emotion_classes"]

    has_human = (
        "human_label" in result.columns
        and clean_labels(result["human_label"]).size > 0
    )

    has_llm = (
        "llm_label" in result.columns
        and clean_labels(result["llm_label"]).size > 0
    )

    # Clip-level predictions
    st.subheader("Clip-level Predictions")

    display_columns = [
        "start_s",
        transcript_col
    ]

    if "human_label" in result.columns:
        display_columns.append("human_label")

    if "llm_label" in result.columns:
        display_columns.append("llm_label")

    display_columns.extend([
        "predicted_emotion",
        "confidence"
    ])

    st.dataframe(
        result[display_columns],
        use_container_width=True
    )

    # Download results
    st.download_button(
        "Download predictions CSV",
        data=result.to_csv(index=False).encode("utf-8"),
        file_name="podcast_emotion_predictions.csv",
        mime="text/csv"
    )

    # Human emotion distribution
    if has_human:

        st.subheader("Human Emotion Distribution")

        human_counts = (
            clean_labels(result["human_label"])
            .value_counts()
        )

        st.bar_chart(human_counts)

    # LLM emotion distribution
    if has_llm:

        st.subheader("LLM Emotion Distribution")

        llm_counts = (
            clean_labels(result["llm_label"])
            .value_counts()
        )

        st.bar_chart(llm_counts)

    # Model prediction distribution
    st.subheader("Predicted Emotion Distribution")

    predicted_counts = (
        result["predicted_emotion"]
        .value_counts()
        .reindex(emotion_classes, fill_value=0)
    )

    st.bar_chart(predicted_counts)

    # Predicted emotion trends
    st.subheader(
        "Predicted Emotion Trends (5-minute intervals)"
    )

    show_emotion_trends(
        result,
        "predicted_emotion",
        "Predicted Emotion Trends"
    )

    # Human emotion trends
    if has_human:

        st.subheader(
            "Human Emotion Trends (5-minute intervals)"
        )

        show_emotion_trends(
            result,
            "human_label",
            "Human Emotion Trends"
        )

    # LLM emotion trends
    if has_llm:

        st.subheader(
            "LLM Emotion Trends (5-minute intervals)"
        )

        show_emotion_trends(
            result,
            "llm_label",
            "LLM Emotion Trends"
        )

    # Per-clip emotion timeline
    st.subheader("Per-Clip Emotion Timeline")

    timeline = result.sort_values(
        "start_s"
    ).copy()

    timeline["time_minutes"] = (
        timeline["start_s"] / 60
    )

    fig, ax = plt.subplots(figsize=(12, 3))

    categories = sorted(
        timeline["predicted_emotion"].dropna().unique()
    )

    codes = pd.Categorical(
        timeline["predicted_emotion"],
        categories=categories
    ).codes

    ax.scatter(
        timeline["time_minutes"],
        codes,
        c=codes
    )

    ax.set_yticks(range(len(categories)))
    ax.set_yticklabels(categories)

    ax.set_xlabel("Time (minutes)")
    ax.set_ylabel("Predicted emotion")

    ax.set_title(
        "Predicted Emotion Across Podcast Timeline"
    )

    ax.grid(alpha=0.2)

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)
