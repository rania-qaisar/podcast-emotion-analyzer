# Podcast Emotion Analyzer

A Deep Learning course project for analyzing emotions in podcast segments, studying emotional patterns over time, and exploring emotion classification using original and human-corrected transcripts.

## Project Overview

This project investigates emotion classification in podcast conversations using multilingual text embeddings and machine learning models.

It compares automatically generated Qwen emotion labels with human annotations and evaluates how transcript quality and text representation affect emotion classification.

The project also includes an interactive Streamlit application that predicts emotions from uploaded podcast segment CSV files.

## Objectives

- Analyze emotions in podcast segments.
- Compare Qwen-generated labels with human annotations.
- Generate embeddings from original and human-corrected transcripts.
- Evaluate emotion classification using Logistic Regression and neural networks.
- Explore emotion trends and transitions over time.
- Develop an interactive application for podcast emotion analysis.

## Dataset Description

The research dataset contains:

- **4 podcast episodes**
- **568 annotated segments**
- **19 columns**
- Original Whisper transcripts
- Human-corrected transcripts
- Qwen-generated emotion labels
- Human emotion labels
- Episode-level genre information

The dataset covers two genres:

- Politics
- Information Technology

The dataset and original audio files are not included in this public repository.

## Methodology

### 1. Transcript Processing

Two transcript versions were used:

- Original Whisper transcripts
- Human-corrected transcripts

Both versions were processed independently to study the effect of transcript correction.

### 2. Text Embeddings

Two multilingual text encoders were explored:

- XLM-RoBERTa Base (768-dimensional embeddings)
- Multilingual MiniLM (384-dimensional embeddings)

An autoencoder was also used to reduce embeddings to two dimensions for visualization.

### 3. Emotion Classification

The following classification approaches were evaluated:

- Logistic Regression
- PyTorch Multilayer Perceptron (MLP)
- Focal Loss with Class-Balanced Sampling

Models were trained using Qwen-generated labels and human labels, with evaluation against held-out human annotations.

### 4. Emotion Analysis

The project includes:

- Emotion distribution analysis
- Five-minute emotion trend analysis
- Emotion transition analysis
- Genre-based emotion comparisons
- Confusion matrices and classification reports
- Error analysis

## Experimental Results

The best experimental results across the evaluated configurations were:

| Model | Training Labels | Accuracy | Macro F1 | Cohen's Kappa |
|---|---|---:|---:|---:|
| Logistic Regression | Qwen | 0.4696 | 0.0865 | 0.0772 |
| MLP | Qwen | 0.4901 | 0.0646 | 0.0807 |
| Focal Loss + Balanced Sampling | Human | 0.3670 | 0.0711 | 0.0523 |

The results show that accuracy alone does not reflect balanced performance across emotion classes. The models struggled particularly with minority emotions.

These are experimental evaluation results, not a separate benchmark claim for the final full-data deployment models.

## Streamlit Application

The project includes an interactive application for podcast emotion prediction.

### Features

- CSV file upload
- Automatic transcript-column detection
- Clip-level emotion predictions
- Prediction confidence scores
- Downloadable prediction results
- Emotion distribution visualization
- Five-minute emotion trend visualization
- Per-clip emotion timeline

### Transcript Selection

The application supports two transcript columns:

- `human_transcript`: Uses the human-corrected transcript model.
- `transcript`: Uses the original transcript model.

If both columns are available, the application prioritizes `human_transcript`.

The uploaded CSV must contain `start_s` and at least one supported transcript column.

## Installation and Usage

Clone the repository:

```bash
git clone https://github.com/rania-qaisar/podcast-emotion-analyzer.git
cd podcast-emotion-analyzer
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

Upload a CSV file containing the required timestamp and transcript columns to generate predictions and visualizations.

## Technologies Used

- Python
- PyTorch
- Scikit-learn
- Sentence Transformers
- XLM-RoBERTa
- Multilingual MiniLM
- Pandas
- NumPy
- Matplotlib
- Streamlit
- Joblib

## Repository Contents

- `app.py` — Streamlit application
- `requirements.txt` — Required Python libraries
- `emotion_model_original.pkl` — Original transcript classification model
- `emotion_model_corrected.pkl` — Human-corrected transcript classification model
- `scaler_original.pkl` — Original transcript embedding scaler
- `scaler_corrected.pkl` — Corrected transcript embedding scaler
- `label_encoder.pkl` — Emotion label encoder

## Contributors

**Rania Qaisar**

Deep Learning Project
