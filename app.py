from flask import Flask, render_template, request, send_from_directory
import os
import sqlite3
from datetime import datetime

from utils.ocr import extract_text
from utils.preprocess import clean_text
from utils.prediction import predict_news

app = Flask(__name__)

# Upload folder
UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Database
DB_PATH = "database/news_history.db"

os.makedirs("database", exist_ok=True)


# Create Table
def create_table():

    conn = sqlite3.connect(DB_PATH)

    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS history(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        prediction TEXT,
        confidence REAL,
        date_time TEXT
    )
    """)

    conn.commit()
    conn.close()


create_table()


# Home Page
@app.route("/")
def home():
    return render_template("index.html")


# Show uploaded image
@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(
        app.config["UPLOAD_FOLDER"],
        filename
    )


# History Page
@app.route("/history")
def history():

    conn = sqlite3.connect(DB_PATH)

    cursor = conn.cursor()

    cursor.execute("""
    SELECT * FROM history
    ORDER BY id DESC
    """)

    records = cursor.fetchall()

    conn.close()

    return render_template(
        "history.html",
        records=records
    )


# Prediction Route
@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return "No image uploaded"

    file = request.files["image"]

    if file.filename == "":
        return "No image selected"

    filepath = os.path.join(
        app.config["UPLOAD_FOLDER"],
        file.filename
    )

    file.save(filepath)

    try:

        # OCR
        extracted_text = extract_text(filepath)

        print("\n===== OCR TEXT =====")
        print(extracted_text)
        print("====================")

        # OCR Validation
        if len(extracted_text.strip()) < 20:

            return render_template(
                "result.html",
                prediction="TEXT NOT DETECTED",
                confidence=0,
                extracted_text=extracted_text,
                image_path=file.filename
            )

        # NLP Cleaning
        cleaned_text = clean_text(extracted_text)

        print("\n===== CLEANED TEXT =====")
        print(cleaned_text[:500])
        print("========================")

        # Word Count
        word_count = len(cleaned_text.split())

        print("\n===== WORD COUNT =====")
        print(word_count)
        print("======================")

        # Prediction
        prediction, confidence = predict_news(
            cleaned_text
        )

        print("\n===== PREDICTION =====")
        print("Prediction:", prediction)
        print("Confidence:", confidence)
        print("======================")

        # UNCERTAIN Logic
        if confidence < 60:
            prediction = "UNCERTAIN"

        # Save to Database
        conn = sqlite3.connect(DB_PATH)

        cursor = conn.cursor()

        cursor.execute("""
        INSERT INTO history(
            prediction,
            confidence,
            date_time
        )
        VALUES (?, ?, ?)
        """, (
            prediction,
            confidence,
            datetime.now().strftime(
                "%d-%m-%Y %H:%M:%S"
            )
        ))

        conn.commit()
        conn.close()

        return render_template(
            "result.html",
            prediction=prediction,
            confidence=round(confidence, 2),
            extracted_text=extracted_text,
            image_path=file.filename
        )

    except Exception as e:
        return f"Error: {str(e)}"


if __name__ == "__main__":
    app.run(debug=True)