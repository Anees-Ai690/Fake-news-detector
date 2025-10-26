# predict.py
# Load the trained fake news detection model and make predictions

import joblib

# ---- Step 1: Load the saved model and vectorizer ----
model = joblib.load('model.joblib')
vectorizer = joblib.load('vectorizer.joblib')

print("✅ Model and vectorizer loaded successfully!")

# ---- Step 2: Get user input ----
print("\n📰 Enter a news headline or short article to check if it's real or fake:")
user_input = input("Your text: ")

# ---- Step 3: Preprocess and predict ----
input_tfidf = vectorizer.transform([user_input])
prediction = model.predict(input_tfidf)[0]

# ---- Step 4: Show result ----
if prediction == "FAKE":
    print("\n🚨 This news seems to be FAKE.")
else:
    print("\n✅ This news seems to be REAL.")