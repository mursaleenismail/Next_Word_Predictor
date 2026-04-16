import streamlit as st
import requests

st.title("Next Word Prediction")

input_text = st.text_input("Enter your text:")

if st.button("Predict Next Word"):
    if input_text.strip() == "":
        st.warning("Please enter some text first!")
    else:
        # Call FastAPI backend
        try:
            response = requests.post(
                "http://127.0.0.1:8000/predict",
                json={"text": input_text}
            )
            data = response.json()
            st.success(f"Next word: {data['next_word']}")
        except Exception as e:
            st.error(f"Error connecting to API: {e}")
