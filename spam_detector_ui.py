import streamlit as st
import pandas as pd
import joblib
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
import numpy as np

# SETUP: Load Assets and Define Preprocessing (Reuse Core Logic)

# Load saved model and vectorizer
try:
    model = joblib.load('mnb_spam_model.pkl')
    vectorizer = joblib.load('tfidf_vectorizer.pkl')
except FileNotFoundError:
    st.error("Error: Model or Vectorizer files not found. Make sure 'mnb_spam_model.pkl' and 'tfidf_vectorizer.pkl' are in the same directory.")
    st.stop()

# Initialize NLTK components for preprocessing
try:
    lemmatizer = WordNetLemmatizer()
    cached_stopwords = set(stopwords.words('english'))
except LookupError:
    # Handle case if nltk.download() wasn't run
    # For a Streamlit app, it's safer to handle the download outside of the app run.
    st.warning("NLTK data not found. Preprocessing might be incomplete.")
    cached_stopwords = set() 

# Preprocessing Function (from your original script)
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    words = text.split()
    cleaned_words = [
        lemmatizer.lemmatize(word) for word in words 
        if word not in cached_stopwords
    ]
    return " ".join(cleaned_words)

# Prediction Function
def classify_sms(raw_sms):
    cleaned_sms = preprocess_text(raw_sms)
    sms_features = vectorizer.transform([cleaned_sms])
    
    prediction_numeric = model.predict(sms_features)[0]
    confidence = model.predict_proba(sms_features)[0][prediction_numeric]
    
    prediction_label = 'spam' if prediction_numeric == 1 else 'ham'
    
    return prediction_label, confidence

# UI Layout and Functionality

st.set_page_config(page_title="SMS Spam Detection System", layout="wide")

st.title("✉️ SMS Spam Detection")
st.markdown("---")

# Prediction Interface
st.header("1. Live SMS Prediction")
input_sms = st.text_area("Enter SMS Message to Classify:", 
                         "WINNER! You have won a £1000 prize! Text 'CLAIM' to 81010 now!", 
                         height=150)

if st.button("Classify SMS"):
    if input_sms:
        label, confidence = classify_sms(input_sms)
        
        # Display Results
        if label == 'spam':
            st.error(f"Prediction: **{label.upper()}**")
        else:
            st.success(f"Prediction: **{label.upper()}**")
            
        st.info(f"Confidence Score: **{confidence:.4f}**")
        st.write(f"Preprocessed Message: *{preprocess_text(input_sms)}*")
    else:
        st.warning("Please enter a message to classify.")

st.markdown("---")

# Model Evaluation Visualizations

st.header("2. Model Evaluation and Performance")

# Function to generate and display Evaluation Metrics and Plots 
@st.cache_data
def load_and_evaluate_data():
    # Load data for full evaluation (Error handling assumed correct format now)
    try:
        df = pd.read_csv('sms_spam_data.csv', encoding='latin-1') 
        df.rename(columns={'sms': 'message', 'label': 'label_encoded'}, inplace=True)
        df['label'] = df['label_encoded'].map({0: 'ham', 1: 'spam'})
        df.dropna(subset=['label_encoded'], inplace=True)
        
        # Split and vectorizer data exactly as in the training script
        X = df['message'].apply(preprocess_text) # Re-preprocess all data
        y = df['label_encoded']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        
        X_test_features = vectorizer.transform(X_test)
        y_pred = model.predict(X_test_features)
        
        return y_test, y_pred
    except Exception as e:
        st.error(f"Error during evaluation setup: {e}")
        return None, None

y_test, y_pred = load_and_evaluate_data()

if y_test is not None:
    # Confusion Matrix Plot
    st.subheader("Confusion Matrix")
    cm = confusion_matrix(y_test, y_pred)
    
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Ham (0)', 'Spam (1)'], 
                yticklabels=['Ham (0)', 'Spam (1)'], ax=ax)
    ax.set_title("Model Confusion Matrix")
    ax.set_ylabel('True Label')
    ax.set_xlabel('Predicted Label')
    st.pyplot(fig)
    
    st.caption(f"**Interpretation:** The model had **{cm[0, 1]} False Positives** (ham blocked) and **{cm[1, 0]} False Negatives** (spam missed).")

    # Classification Report (Metrics Table)
    st.subheader("Classification Report (Key Metrics)")
    
    # Generate the report dictionary
    report = classification_report(y_test, y_pred, target_names=['Ham', 'Spam'], output_dict=True)
    report_df = pd.DataFrame(report).transpose().round(4)
    report_df.loc[['Ham', 'Spam', 'accuracy', 'macro avg', 'weighted avg'], :]
    
    st.dataframe(report_df)
    
    st.markdown(f"**Key Result:** High **Spam Precision ({report['Spam']['precision']:.4f})** means almost no ham messages are blocked!")
