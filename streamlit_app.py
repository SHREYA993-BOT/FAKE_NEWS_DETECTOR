import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import os

# Title
st.title("📰 Fake News Detector")

# Sidebar
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Predict News", "Data Analysis"])

# Load model and vectorizer
model_path = '../saved_models/fake_news_model.pkl'
vectorizer_path = '../saved_models/tfidf_vectorizer.pkl'

if os.path.exists(model_path) and os.path.exists(vectorizer_path):
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
else:
    st.error("❌ Model or vectorizer file not found.")
    st.stop()

# Prediction
if page == "Predict News":
    st.subheader("Enter the news text to classify:")
    text_input = st.text_area("News Text:")

    if st.button("Predict"):
        if text_input.strip():
            vectorized = vectorizer.transform([text_input])
            prediction = model.predict(vectorized)[0]
            label = "🟢 REAL News" if prediction == 1 else "🔴 FAKE News"
            st.success(f"Prediction: {label}")
        else:
            st.warning("Please enter some news text.")

# Data Analysis
else:
    st.subheader("📊 Data Visualizations")

    # Load cleaned data
    data_path = "../data/clean_data.csv"
    if not os.path.exists(data_path):
        st.error("❌ Cleaned data not found.")
        st.stop()

    df = pd.read_csv(data_path)

    # Show basic data
    st.subheader("Sample Cleaned Data")
    st.write(df.head())

    # Label distribution
    st.subheader("Label Distribution")
    label_counts = df['label'].value_counts()
    st.bar_chart(label_counts)

    # Word count distribution
    st.subheader("Text Length Distribution")
    df['text_length'] = df['text'].apply(lambda x: len(str(x).split()))
    plt.figure(figsize=(10, 5))
    plt.hist(df['text_length'], bins=30, edgecolor='black')
    plt.xlabel("Number of Words in Text")
    plt.ylabel("Frequency")
    st.pyplot(plt)

    # Add saved plots
    plots_path = "plots"
    if os.path.exists(plots_path):
        for plot_file in os.listdir(plots_path):
            if plot_file.endswith(".png"):
                st.image(f"{plots_path}/{plot_file}", caption=plot_file, use_container_width=True)
