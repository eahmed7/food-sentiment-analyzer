import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.calibration import CalibratedClassifierCV
import joblib
import os

# Load dataset
df = pd.read_csv("data/reviews.csv")

print(f"Loaded {len(df)} reviews")
print(f"Positive: {len(df[df['sentiment'] == 'positive'])}")
print(f"Negative: {len(df[df['sentiment'] == 'negative'])}")

# Split input/output
X = df["review"]
y = df["sentiment"]

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create vectorizer
vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    min_df=2,
    stop_words='english'
)

# Train vectorizer
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Create base classifier
base_classifier = LogisticRegression(
    max_iter=1000,
    C=2.0,  # Increased regularization strength for better confidence
    class_weight='balanced'
)

# Calibrate probabilities for better confidence scores
print("\nTraining and calibrating model...")
classifier = CalibratedClassifierCV(base_classifier, cv=5, method='sigmoid')
classifier.fit(X_train_vec, y_train)

# Test accuracy
y_pred = classifier.predict(X_test_vec)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n✅ Model trained successfully!")
print(f"Accuracy on test set: {accuracy * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Create pipeline with trained components
model = make_pipeline(vectorizer, classifier)

# Save model
os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/sentiment_model.pkl")

print("\n✅ Model saved to model/sentiment_model.pkl")