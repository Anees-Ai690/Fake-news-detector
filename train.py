# train.py
# Simple Fake News Detection Model using Python & Machine Learning

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib

# ---- Step 1: Load dataset ----
# If you don’t have a dataset yet, this small sample is for testing
data = {
    'text': [
        'Breaking news: Scientists discover water on Mars!',
        'You won a free iPhone! Click this link to claim now!',
        'Elections were rigged says anonymous source!',
        'NASA announces mission to study Saturn’s rings.',
        'Earn $5000 per day working from home!!!'
    ],
    'label': ['REAL', 'FAKE', 'FAKE', 'REAL', 'FAKE']
}

df = pd.DataFrame(data)

# ---- Step 2: Split data ----
X_train, X_test, y_train, y_test = train_test_split(
    df['text'], df['label'], test_size=0.3, random_state=42
)

# ---- Step 3: Convert text to numbers ----
vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# ---- Step 4: Train the model ----
model = LogisticRegression()
model.fit(X_train_tfidf, y_train)

# ---- Step 5: Test the model ----
y_pred = model.predict(X_test_tfidf)
print("✅ Model accuracy:", accuracy_score(y_test, y_pred))

# ---- Step 6: Save model and vectorizer ----
joblib.dump(model, 'model.joblib')
joblib.dump(vectorizer, 'vectorizer.joblib')

print("🎉 Training complete! Model and vectorizer saved successfully.")