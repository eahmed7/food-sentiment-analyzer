from flask import Flask, render_template, request
import joblib
import os

# --- Flask app ---
app = Flask(__name__)

# --- Load or train model ---
MODEL_PATH = "model/sentiment_model.pkl"
DATA_PATH = "data/reviews.csv"

if not os.path.exists(MODEL_PATH):
    import pandas as pd
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.pipeline import make_pipeline

    print("Training model...")
    df = pd.read_csv(DATA_PATH)
    X = df["review"]
    y = df["sentiment"]

    model = make_pipeline(TfidfVectorizer(), MultinomialNB())
    model.fit(X, y)
    os.makedirs("model", exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print("Model trained and saved!")
else:
    print("Loading existing model...")
    model = joblib.load(MODEL_PATH)

# --- Prediction function ---
def predict_sentiment(text):
    return model.predict([text])[0]

# --- Routes ---
@app.route("/", methods=["GET", "POST"])
def home():
    result = ""
    if request.method == "POST":
        review = request.form.get("review")
        if review:
            result = predict_sentiment(review)
    return render_template("index.html", result=result)

# --- Run app ---
if __name__ == "__main__":
    # Make Flask listen on all interfaces and show messages in terminal
    app.run(host="127.0.0.1", port=5000, debug=True)

