# 🎬 IMDb Sentiment Analysis

This project is a **Natural Language Processing (NLP)** application that classifies movie reviews as **positive or negative**.

## 🚀 Features
- Text preprocessing (HTML removal, stopwords, cleaning)
- TF-IDF vectorization
- Logistic Regression model
- Hyperparameter tuning with GridSearchCV
- Streamlit web app for real-time predictions

## 📊 Model Performance
- Accuracy: ~89%
- F1 Score: ~0.89

## 🧠 Tech Stack
- Python
- scikit-learn
- NLTK
- Streamlit

## Project Structure:
models/ → trained model & vectorizer  
app.py → Streamlit app  
notebooks/ → development notebook  

## 📌 Dataset
IMDb 50K Movie Reviews Dataset (Kaggle)


## 💡 Example
Input:
"I absolutely loved this movie!"
Output:
Positive ✅

## Dataset
The dataset is not included in this repository due to size limits.  
You can download it from Kaggle: https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews

## ▶️ How to Run

```bash
pip install -r requirements.txt
streamlit run app.py
```
