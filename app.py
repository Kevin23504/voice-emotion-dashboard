import streamlit as st
import librosa
import numpy as np
import torch
import pandas as pd
import plotly.express as px
from transformers import Wav2Vec2ForSequenceClassification, Wav2Vec2FeatureExtractor
import tempfile

@st.cache_resource
def load_model():
    model_name = "superb/wav2vec2-base-superb-er"
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_name)
    model = Wav2Vec2ForSequenceClassification.from_pretrained(model_name)
    return feature_extractor, model

feature_extractor, model = load_model()
emotion_labels = model.config.id2label

def analyze_audio(file_path):
    y, sr = librosa.load(file_path, sr=16000)
    chunk_duration = 3
    chunk_samples = chunk_duration * sr

    results = []
    previous_emotion = None
    emotion_changes = []

    for i in range(0, len(y), chunk_samples):
        chunk = y[i:i+chunk_samples]
        if len(chunk) < chunk_samples:
            break

        inputs = feature_extractor(chunk, sampling_rate=sr, return_tensors="pt", padding=True)

        with torch.no_grad():
            logits = model(**inputs).logits

        predicted_id = torch.argmax(logits, dim=-1).item()
        emotion = emotion_labels[predicted_id]

        timestamp = i / sr
        minute = int(timestamp // 60)
        second = int(timestamp % 60)
        time_label = f"{minute:02d}:{second:02d}"

        results.append({
            "Time": time_label,
            "Emotion": emotion
        })

        if previous_emotion and emotion != previous_emotion:
            emotion_changes.append(
                f"Emotion changed at {time_label}: {previous_emotion} → {emotion}"
            )

        previous_emotion = emotion

    df = pd.DataFrame(results)
    return df, emotion_changes


st.title("🎤 Voice Emotion Analysis Dashboard")

uploaded_file = st.file_uploader("Upload WAV audio file", type=["wav"])

if uploaded_file is not None:
    st.audio(uploaded_file)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    st.write("Analyzing audio...")

    df, changes = analyze_audio(tmp_path)

    st.success("Analysis Complete")

    st.subheader("Emotion Timeline")
    fig_line = px.line(df, x="Time", y="Emotion", markers=True)
    st.plotly_chart(fig_line, use_container_width=True)

    st.subheader("Emotion Distribution")
    fig_bar = px.histogram(df, x="Emotion")
    st.plotly_chart(fig_bar, use_container_width=True)

    st.subheader("Emotion Change Points")
    for change in changes:
        st.write(change)

