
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

@st.cache_resource
def load_encoder():
    return SentenceTransformer(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )

@st.cache_resource
def load_artifacts(transcript_type):
    model = joblib.load(APP_DIR / f"emotion_model_{transcript_type}.pkl")
    scaler = joblib.load(APP_DIR / f"scaler_{transcript_type}.pkl")
    labels = joblib.load(APP_DIR / "label_encoder.pkl")
    return model, scaler, labels

st.title("🎙️ Podcast Emotion Analyzer")
st.write("Upload a podcast segment CSV to predict emotions and explore emotion trends.")

uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
    except Exception as e:
        st.error(f"Could not read CSV: {e}")
        st.stop()

    if "start_s" not in df.columns:
        st.error("CSV must contain a 'start_s' column.")
        st.stop()

    if "human_transcript" in df.columns:
        transcript_col = "human_transcript"
        model_type = "corrected"
    elif "transcript" in df.columns:
        transcript_col = "transcript"
        model_type = "original"
    else:
        st.error("CSV must contain either 'human_transcript' or 'transcript'.")
        st.stop()

    if df.empty:
        st.error("The uploaded CSV is empty.")
        st.stop()

    df["start_s"] = pd.to_numeric(df["start_s"], errors="coerce")
    if df["start_s"].isna().any():
        st.error("'start_s' must contain valid numeric timestamps.")
        st.stop()

    df[transcript_col] = df[transcript_col].fillna("").astype(str)
    if (df[transcript_col].str.strip() == "").all():
        st.error("No usable transcript text found.")
        st.stop()

    st.success(
        f"Validated {len(df)} clips. Using '{transcript_col}' "
        f"with the {model_type} model."
    )

    if st.button("Analyze podcast", type="primary"):
        model, scaler, labels = load_artifacts(model_type)
        encoder = load_encoder()

        progress = st.progress(0, text="Generating embeddings...")
        embeddings = encoder.encode(
            df[transcript_col].tolist(),
            batch_size=32,
            convert_to_numpy=True,
            show_progress_bar=False
        )

        progress.progress(65, text="Predicting emotions...")
        X_scaled = scaler.transform(embeddings)
        predictions = model.predict(X_scaled)
        probabilities = model.predict_proba(X_scaled)

        result = df.copy()
        result["predicted_emotion"] = labels.inverse_transform(predictions)
        result["confidence"] = probabilities.max(axis=1)

        progress.progress(100, text="Analysis complete!")
        st.session_state["analysis_result"] = result
        st.session_state["transcript_col"] = transcript_col

if "analysis_result" in st.session_state:
    result = st.session_state["analysis_result"]
    transcript_col = st.session_state["transcript_col"]

    st.subheader("Clip-level Predictions")
    st.dataframe(
        result[["start_s", transcript_col, "predicted_emotion", "confidence"]],
        use_container_width=True
    )

    st.download_button(
        "Download predictions CSV",
        data=result.to_csv(index=False).encode("utf-8"),
        file_name="podcast_emotion_predictions.csv",
        mime="text/csv"
    )

    st.subheader("Emotion Distribution")
    st.bar_chart(result["predicted_emotion"].value_counts())

    st.subheader("Emotion Trends (5-minute intervals)")
    trend_data = result.copy()
    trend_data["time_bin"] = ((trend_data["start_s"] // 300) * 5).astype(int)

    trend = pd.crosstab(
        trend_data["time_bin"],
        trend_data["predicted_emotion"],
        normalize="index"
    ) * 100

    st.line_chart(trend)

    st.subheader("Per-Clip Emotion Timeline")
    timeline = result.sort_values("start_s").copy()
    timeline["time_minutes"] = timeline["start_s"] / 60

    fig, ax = plt.subplots(figsize=(12, 3))
    categories = sorted(timeline["predicted_emotion"].unique())
    codes = pd.Categorical(
        timeline["predicted_emotion"], categories=categories
    ).codes

    ax.scatter(timeline["time_minutes"], codes, c=codes)
    ax.set_yticks(range(len(categories)))
    ax.set_yticklabels(categories)
    ax.set_xlabel("Time (minutes)")
    ax.set_ylabel("Predicted emotion")
    ax.grid(alpha=0.2)
    st.pyplot(fig)
