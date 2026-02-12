import streamlit as st
import joblib
import sys
import os

# Get base directory of this file
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Add src folder to python path
SRC_PATH = os.path.join(BASE_DIR, "..", "src")
sys.path.append(SRC_PATH)

from preprocessing import clean_text

# Load model and vectorizer using absolute paths
MODEL_PATH = os.path.join(BASE_DIR, "..", "model", "sentiment_model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "..", "model", "tfidf.pkl")

model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)

st.title("Flipkart Review Sentiment Analyzer")

review = st.text_area("Enter your review:")

if st.button("Analyze"):

    cleaned = clean_text(review)
    vector = vectorizer.transform([cleaned])

    prediction = model.predict(vector)

    if prediction[0] == 1:
        st.success("Positive Review")
    else:
        st.error("Negative Review")
