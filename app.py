# app.py
# Flask Web App for Fake News Detection

from flask import Flask, render_template_string, request
import joblib

# ---- Step 1: Load model and vectorizer ----
model = joblib.load('model.joblib')
vectorizer = joblib.load('vectorizer.joblib')

# ---- Step 2: Initialize Flask app ----
app = Flask(__name__)

# ---- Step 3: Basic HTML template ----
HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Fake News Detector</title>
    <style>
        body { font-family: Arial; text-align: center; padding: 50px; background: #f0f2f5; }
        h1 { color: #333; }
        textarea { width: 80%; height: 100px; padding: 10px; font-size: 16px; }
        button { margin-top: 20px; padding: 10px 30px; font-size: 16px; cursor: pointer; }
        .result { margin-top: 30px; font-size: 18px; font-weight: bold; }
    </style>
</head>
<body>
    <h1>🧠 Fake News Detector</h1>
    <form method="POST">
        <textarea name="text" placeholder="Enter news headline or article here..."></textarea><br>
        <button type="submit">Check News</button>
    </form>
    {% if prediction %}
        <div class="result">
            {% if prediction == 'FAKE' %}
                🚨 This news seems to be <span style="color:red;">FAKE</span>.
            {% else %}
                ✅ This news seems to be <span style="color:green;">REAL</span>.
            {% endif %}
        </div>
    {% endif %}
</body>
</html>
"""

# ---- Step 4: Define route ----
@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    if request.method == "POST":
        text = request.form["text"]
        tfidf = vectorizer.transform([text])
        prediction = model.predict(tfidf)[0]
    return render_template_string(HTML_TEMPLATE, prediction=prediction)

# ---- Step 5: Run app ----
if __name__ == "__main__":
    app.run(debug=True)