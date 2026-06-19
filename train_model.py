import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

from utils.preprocess import clean_text

# Load dataset
df = pd.read_csv("dataset/news.csv")

print("Dataset Shape:")
print(df.shape)

print("\nLabel Counts:")
print(df["label"].value_counts())

# Features and labels
X = df["text"].fillna("").apply(clean_text)
y = df["label"]

# TF-IDF Vectorization
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=5000
)

X_vector = vectorizer.fit_transform(X)

# Split Dataset (80% Training, 20% Testing)
X_train, X_test, y_train, y_test = train_test_split(
    X_vector,
    y,
    test_size=0.2,
    random_state=42
)

# Train Model
model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

# Test Model
y_pred = model.predict(X_test)

# Calculate Accuracy
accuracy = accuracy_score(y_test, y_pred)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

print("\n========================")
print("Model Accuracy:")
print(round(accuracy * 100, 2), "%")
print("========================")

print("\n========================")
print("Confusion Matrix:")
print(cm)
print("========================")

# Save Model
joblib.dump(model, "models/model.pkl")
joblib.dump(vectorizer, "models/vectorizer.pkl")

print("\nModel trained successfully!")