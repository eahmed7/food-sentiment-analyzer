from flask import Flask, request, jsonify, render_template
import joblib
import os

app = Flask(__name__)

# Load the trained model
model_path = "model/sentiment_model.pkl"

if os.path.exists(model_path):
    model = joblib.load(model_path)
    print("Model loaded successfully!")
else:
    print(f"Warning: Model not found at {model_path}")
    model = None

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded"}), 500
    
    data = request.get_json()
    review = data.get("review", "")
    
    if not review:
        return jsonify({"error": "No review provided"}), 400
    
    # Make prediction
    prediction = model.predict([review])[0]
    
    # Get confidence (probability)
    probabilities = model.predict_proba([review])[0]
    confidence = max(probabilities) * 100
    
    return jsonify({
        "sentiment": prediction,
        "confidence": round(confidence, 2)
    })

if __name__ == "__main__":
    app.run(debug=True)