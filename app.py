# app.py
import streamlit as st
import pickle
import re
from bs4 import BeautifulSoup
from nltk.corpus import stopwords
import nltk


nltk.download('stopwords')


with open("models/best_logreg_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("models/tfidf_vectorizer.pkl", "rb") as f:
    tfidf = pickle.load(f)


st.set_page_config(page_title="IMDb Sentiment Analysis", page_icon="🎬", layout="centered")
st.title("IMDb Movie Review Sentiment Analysis 🎬")


st.sidebar.header("About")
st.sidebar.info(
    """
**IMDb Sentiment Analysis**  
- Dataset: IMDb 50k reviews  
- Model: Logistic Regression + TF-IDF  
- Accuracy: ~89%  
- Type a review or select an example below
"""
)


def preprocess_text(text):
    text = BeautifulSoup(text, "html.parser").get_text()
    text = re.sub("[^a-zA-Z]", " ", text)
    text = text.lower().split()
    stop_words = set(stopwords.words("english"))
    text = [w for w in text if w not in stop_words]
    return " ".join(text)


example = st.selectbox(
    "Or choose an example review:",
    options=[
        "",
        "I absolutely loved this movie! The acting was amazing and the story kept me hooked.",
        "I hated this movie. The plot was confusing and the acting was terrible.",
        "Fantastic visuals and a heartwarming plot, highly recommended!",
        "Disappointing and boring, I almost fell asleep halfway through."
    ]
)


user_input = st.text_area("Write your review here:", value=example, height=120)


if st.button("Predict Sentiment"):
    if user_input.strip() == "":
        st.warning("Please enter a review!")
    else:
        clean_text = preprocess_text(user_input)
        vect_text = tfidf.transform([clean_text])


        pred = model.predict(vect_text)[0]
        proba = model.predict_proba(vect_text)[0]
        sentiment = "Positive ✅" if pred == 1 else "Negative ❌"

        if pred == 1:
            st.success(f"Predicted Sentiment: {sentiment}")
        else:
            st.error(f"Predicted Sentiment: {sentiment}")

        st.info(f"Confidence: Positive {proba[1]:.2f} | Negative {proba[0]:.2f}")