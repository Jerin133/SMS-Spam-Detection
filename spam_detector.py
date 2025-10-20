import pandas as pd
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import joblib

# Setup and Data Loading (FINAL CORRECTION for CSV with Header)
try:
    # Load the file assuming it is comma-separated and HAS a header row (header=0 is default).
    df = pd.read_csv('sms_spam_data.csv', encoding='latin-1') 
    
    # Rename columns for project clarity: 'sms' -> 'message', 'label' -> 'label_encoded' (since it's 0/1)
    # The output from your previous run indicated the columns were 'sms' and 'label'.
    if 'sms' in df.columns and 'label' in df.columns:
        df.rename(columns={'sms': 'message', 'label': 'label_encoded'}, inplace=True)
        
        # Add a string label column for inference output later, based on the 0/1
        df['label'] = df['label_encoded'].map({0: 'ham', 1: 'spam'})
        
        # Select only the relevant columns and drop any 'Unnamed' columns
        df = df[['label', 'message', 'label_encoded']]
    else:
        # If the file is a different format (e.g., the original UCI one with 'ham'/'spam' strings first)
        raise ValueError("Unexpected column names. Please ensure your CSV uses 'sms' and 'label' headers.")
    
    # Remove any rows with missing labels (this addresses the NaN issue by cleaning the dataset)
    df.dropna(subset=['label_encoded'], inplace=True)

    print(f"Dataset loaded. Shape: {df.shape}")
    print("--- Example Data (Cleaned) ---")
    print(df.head())
    
except Exception as e:
    print(f"Loading data failed with error: {e}")
    print("Please ensure 'sms_spam_data.csv' is in your folder and is correctly formatted.")
    exit()

# Text Preprocessing
lemmatizer = WordNetLemmatizer()
try:
    cached_stopwords = set(stopwords.words('english'))
except LookupError:
    print("NLTK data (stopwords/wordnet) not found. Please run nltk.download() separately.")
    cached_stopwords = set() 

def preprocess_text(text):
    # Lowercase
    text = text.lower()
    
    # Remove non-alphabetic characters (keep spaces)
    text = re.sub(r'[^a-z\s]', '', text)
    
    # 3. Tokenization (split into words)
    words = text.split()
    
    # Stopword Removal and Lemmatization
    cleaned_words = [
        lemmatizer.lemmatize(word) for word in words 
        if word not in cached_stopwords
    ]
    
    # Rejoin words into a single string
    return " ".join(cleaned_words)

# Apply preprocessing to the message column
df['cleaned_message'] = df['message'].apply(preprocess_text)
print("\nPreprocessing complete.")
# Print an example to verify preprocessing
print(f"Original Message: {df['message'].iloc[2]}")
print(f"Cleaned Message:  {df['cleaned_message'].iloc[2]}")


# Feature Extraction and Model Training
# X is the cleaned text, y is the integer label (0/1)
X = df['cleaned_message']
y = df['label_encoded']

# Train-test split (80:20, stratified)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Feature extraction: TfidfVectorizer
vectorizer = TfidfVectorizer(max_features=5000)
X_train_features = vectorizer.fit_transform(X_train)
X_test_features = vectorizer.transform(X_test)

# Model training: Naive Bayes
model = MultinomialNB()
model.fit(X_train_features, y_train)
print("\nModel training complete (Multinomial Naive Bayes).")


# Evaluation and Persistence 
# Model evaluation
y_pred = model.predict(X_test_features)
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)

print("\n--- Model Evaluation ---")
print(f"Accuracy: {accuracy:.4f}")
print(f"Precision (Spam): {precision:.4f}")
print(f"Recall (Spam): {recall:.4f}")
print(f"F1 Score: {f1:.4f}")
print("Confusion Matrix (True/Predicted):\n", conf_matrix)

# Save model + vectorizer
joblib.dump(model, 'mnb_spam_model.pkl')
joblib.dump(vectorizer, 'tfidf_vectorizer.pkl')
print("\nModel and Vectorizer saved.")


# Inference Module (Prediction on New Data)
def classify_sms(raw_sms):
    # Load saved components
    loaded_model = joblib.load('mnb_spam_model.pkl')
    loaded_vectorizer = joblib.load('tfidf_vectorizer.pkl')
    
    # Preprocess and Feature Extraction
    cleaned_sms = preprocess_text(raw_sms)
    sms_features = loaded_vectorizer.transform([cleaned_sms])
    
    # Prediction and Confidence
    prediction_numeric = loaded_model.predict(sms_features)[0]
    # Get probability for the predicted class
    confidence = loaded_model.predict_proba(sms_features)[0][prediction_numeric]
    
    prediction_label = 'spam' if prediction_numeric == 1 else 'ham'
    
    return prediction_label, confidence

# Testing on new unseen messages
test_message_ham = "Hey, let's meet tomorrow at 10 AM. Don't forget the project report."
test_message_spam = "Urgent! You have won a £1000 prize! To claim, text 'CLAIM' to 81010 now!"

print("\n--- Prediction Test (Inference) ---")
label_h, conf_h = classify_sms(test_message_ham)
print(f"Message: '{test_message_ham}'")
print(f"Prediction: {label_h} (Confidence: {conf_h:.2f})")

label_s, conf_s = classify_sms(test_message_spam)
print(f"\nMessage: '{test_message_spam}'")
print(f"Prediction: {label_s} (Confidence: {conf_s:.2f})")
