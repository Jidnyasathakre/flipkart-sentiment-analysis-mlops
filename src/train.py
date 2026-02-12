import pandas as pd
from preprocessing import clean_text
from feature_engineering import create_tfidf
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
import joblib

# Load data
df = pd.read_csv('data/data.csv')

# Remove neutral ratings
df = df[df['Ratings'] != 3]
df['sentiment'] = df['Ratings'].apply(lambda x: 1 if x >= 4 else 0)

# Clean text
df['clean_review'] = df['Review text'].apply(clean_text)

X = df['clean_review']
y = df['sentiment']

# Split first (NO DATA LEAKAGE)
X_train_text, X_test_text, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# TF-IDF
vectorizer = create_tfidf()
X_train = vectorizer.fit_transform(X_train_text)
X_test = vectorizer.transform(X_test_text)

# Model
model = LogisticRegression(
    class_weight='balanced',
    max_iter=2000,
    C=2
)

model.fit(X_train, y_train)

# Evaluation
preds = model.predict(X_test)
score = f1_score(y_test, preds)

print("F1 Score:", score)

# Save model
joblib.dump(model, "model/sentiment_model.pkl")
joblib.dump(vectorizer, "model/tfidf.pkl")
