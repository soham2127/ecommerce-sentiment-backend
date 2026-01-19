from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd

app = Flask(__name__)
CORS(app)   # VERY IMPORTANT

@app.route("/")
def home():
    return {"message": "API is running"}

@app.route("/analyze", methods=["POST"])
def analyze():
    if "file" not in request.files:
        return {"error": "No file uploaded"}, 400

    file = request.files["file"]
    df = pd.read_csv(file)

    total = len(df)

    return jsonify({
        "positive": int(total * 0.55),
        "neutral": int(total * 0.25),
        "negative": total - int(total * 0.55) - int(total * 0.25),
        "common_issues": ["late delivery", "bad packaging"],
        "samples": {
            "positive": ["Great product", "Loved it"],
            "negative": ["Very bad", "Stopped working"]
        }
    })

if __name__ == "__main__":
    app.run(debug=True)
