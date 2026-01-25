import streamlit as st
import requests

API_URL = "http://api:8000/predict"

st.set_page_config(page_title="Twitter Sentiment Analysis", layout="centered")

st.title("Twitter Sentiment Analysis")
st.write("Enter text to analyze sentiment using a fine-tuned BERT model.")

text_input = st.text_area("Enter text here")

if st.button("Analyze Sentiment"):
    if text_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        response = requests.post(
            API_URL,
            json={"text": text_input}
        )

        if response.status_code == 200:
            result = response.json()
            st.success(f"Sentiment: {result['sentiment']}")
            st.info(f"Confidence: {result['confidence']:.2f}")
        else:
            st.error("Failed to get response from API.")
