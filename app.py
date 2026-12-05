
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer

st.set_page_config(
    page_title="Podcast Emotion Analyzer",
    page_icon="🎙️",
    layout="wide"
)

APP_DIR = "/content/Podcast_Final_Project/streamlit_app"

@st.cache_resource
def load_models():
    encoder = SentenceTransformer(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    model = joblib.load(f"{APP_DIR}/emotion_model.pkl")
    scaler = joblib.load(f"{APP_DIR}/scaler.pkl")
    labels = joblib.load(f"{APP_DIR}/label_encoder.pkl")
    return encoder, model, scaler, labels

st.title("🎙️ Podcast Emotion Analyzer")
st.write("Upload a podcast transcript CSV to analyze emotions.")

uploaded_file = st.file_uploader(
    "Upload CSV",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    required_columns = ["start_s", "transcript"]
    missing = [c for c in required_columns if c not in df.columns]

    if missing:
        st.error(f"Missing required columns: {missing}")

    elif df.empty or df["transcript"].isna().all():
        st.error("CSV is empty or contains no transcripts.")

    else:
        df = df.copy()
        df["transcript"] = df["transcript"].fillna("").astype(str)
        df["start_s"] = pd.to_numeric(
            df["start_s"], errors="coerce"
        )

        if df["start_s"].isna().any():
            st.error("start_s must contain valid numeric values.")

        elif (df["start_s"] < 0).any():
            st.error("start_s cannot contain negative values.")

        elif (df["transcript"].str.strip() == "").any():
            st.error("Some transcript rows are empty.")

        else:
            st.success(f"CSV validated: {len(df)} clips")

            encoder, model, scaler, labels = load_models()

            progress = st.progress(0)
            status = st.empty()

            texts = df["transcript"].tolist()
            embeddings = []

            batch_size = 32

            for start in range(0, len(texts), batch_size):
                batch = texts[start:start + batch_size]

                batch_embeddings = encoder.encode(
                    batch,
                    convert_to_numpy=True,
                    show_progress_bar=False
                )

                embeddings.extend(batch_embeddings)

                progress.progress(
                    min((start + len(batch)) / len(texts), 1.0)
                )
                status.write(
                    f"Processing clips: {min(start + len(batch), len(texts))}/{len(texts)}"
                )

            X = scaler.transform(np.array(embeddings))
            predictions = labels.inverse_transform(model.predict(X))

            df["predicted_emotion"] = predictions

            probabilities = model.predict_proba(X)
            df["confidence"] = probabilities.max(axis=1)

            status.success("Prediction completed!")

            st.subheader("Clip-wise Predictions")
            st.dataframe(df, use_container_width=True)

            csv = df.to_csv(index=False).encode("utf-8-sig")

            st.download_button(
                "Download Predictions CSV",
                data=csv,
                file_name="podcast_emotion_predictions.csv",
                mime="text/csv"
            )

            st.subheader("Emotion Distribution")
            emotion_counts = df["predicted_emotion"].value_counts()
            st.bar_chart(emotion_counts)

            st.subheader("Emotion Trends (5-minute intervals)")

            df["time_bin"] = (
                (df["start_s"] // 300) * 5
            ).astype(int)

            trend = pd.crosstab(
                df["time_bin"],
                df["predicted_emotion"],
                normalize="index"
            ) * 100

            st.line_chart(trend)

            st.subheader("Per-Clip Emotion Timeline")

            fig, ax = plt.subplots(figsize=(14, 4))
            ax.scatter(
                df["start_s"] / 60,
                df["predicted_emotion"],
                alpha=0.7
            )
            ax.set_xlabel("Time (minutes)")
            ax.set_ylabel("Predicted Emotion")
            ax.set_title("Emotion Timeline")
            ax.grid(True, alpha=0.3)

            st.pyplot(fig)
