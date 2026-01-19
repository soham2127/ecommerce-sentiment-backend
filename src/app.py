import os
import re
import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from collections import Counter

# ---------------- PAGE CONFIG (MUST BE FIRST) ----------------
st.set_page_config(
    page_title="Text2Sentiment",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>

/* Page background */
.stApp {
    background-color: #f0fdf4;
}

/* Main title */
.main-title {
    font-size: 48px;
    font-weight: 800;
    color: #166534;
    text-align: center;
    margin-bottom: 10px;
}

/* Subtitle */
.subtitle {
    font-size: 18px;
    color: #065f46;
    text-align: center;
    max-width: 900px;
    margin: 0 auto 30px auto;
    line-height: 1.6;
}

/* Section headers */
.section-header {
    font-size: 26px;
    font-weight: 700;
    color: #14532d;
    margin-bottom: 15px;
}

/* Card container */
.card {
    background-color: white;
    border-radius: 16px;
    padding: 25px;
    box-shadow: 0 8px 24px rgba(0,0,0,0.06);
    margin-bottom: 30px;
}

/* Metric cards */
[data-testid="metric-container"] {
    background-color: #ecfdf5;
    border: 1px solid #bbf7d0;
    padding: 18px;
    border-radius: 14px;
    box-shadow: 0 4px 10px rgba(0,0,0,0.05);
}

/* Upload box */
[data-testid="stFileUploader"] {
    background-color: #ecfdf5;
    border-radius: 16px;
    padding: 15px;
    border: 2px dashed #22c55e;
}

/* Tables */
.stTable {
    background-color: white;
    border-radius: 12px;
    padding: 10px;
}

/* Info box */
.stAlert {
    border-radius: 14px;
}

</style>
""", unsafe_allow_html=True)

# ---------------- TITLE & SUBTITLE ----------------
st.markdown("<div class='main-title'>Text2Sentiment</div>", unsafe_allow_html=True)

st.markdown("""
<div class="subtitle">
Analyze e-commerce reviews and convert raw customer text into clear sentiment insights
using a trained <b>TF-IDF + Logistic Regression</b> model.
</div>
""", unsafe_allow_html=True)

st.markdown("<hr style='border:1px solid #bbf7d0; margin:30px 0;'>", unsafe_allow_html=True)

# ---------------- PATHS ----------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    tfidf = joblib.load(os.path.join(MODEL_DIR, "tfidf_vectorizer.joblib"))
    model = joblib.load(os.path.join(MODEL_DIR, "logistic_model.joblib"))
    return tfidf, model

tfidf, model = load_model()

# ---------------- TEXT CLEANING ----------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ---------------- PREDICTION ----------------
def predict_sentiment(text):
    cleaned = clean_text(text)
    vector = tfidf.transform([cleaned])
    probs = model.predict_proba(vector)[0]
    classes = model.classes_

    prediction = classes[probs.argmax()]
    confidence = probs.max()

    if confidence < 0.55:
        return "Neutral"

    return prediction

# ---------------- CACHE SENTIMENT ----------------
@st.cache_data(show_spinner=False)
def compute_sentiment(df, text_col):
    df["Sentiment"] = df[text_col].apply(predict_sentiment)
    return df

# ---------------- FILE UPLOAD ----------------
st.markdown("<div class='card'>", unsafe_allow_html=True)
st.subheader("📂 Upload Review Dataset (CSV)")
uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])
st.markdown("</div>", unsafe_allow_html=True)

# ---------------- MAIN LOGIC ----------------
if uploaded_file:
    df = pd.read_csv(uploaded_file)

    TEXT_COLUMN = "text"  # must match training

    if TEXT_COLUMN not in df.columns:
        st.error(f"Column '{TEXT_COLUMN}' not found in dataset.")
        st.stop()

    df[TEXT_COLUMN] = df[TEXT_COLUMN].fillna("").astype(str)
    df = df.drop_duplicates(subset=[TEXT_COLUMN])

    with st.spinner("Analyzing sentiment..."):
        df = compute_sentiment(df, TEXT_COLUMN)

    # ---------------- SENTIMENT OVERVIEW ----------------
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("<div class='section-header'>📊 Sentiment Overview</div>", unsafe_allow_html=True)

    sentiment_counts = df["Sentiment"].value_counts()

    c1, c2, c3 = st.columns(3)
    c1.metric("Positive", sentiment_counts.get("Positive", 0))
    c2.metric("Neutral", sentiment_counts.get("Neutral", 0))
    c3.metric("Negative", sentiment_counts.get("Negative", 0))

    fig, ax = plt.subplots(figsize=(5, 3))
    ax.bar(
        sentiment_counts.index,
        sentiment_counts.values,
        color=["#16a34a", "#a3e635", "#dc2626"]
    )
    ax.set_title("Sentiment Distribution", fontsize=13, color="#166534")

    left, center, right = st.columns([1, 2, 1])
    with center:
        st.pyplot(fig)

    st.markdown("</div>", unsafe_allow_html=True)

    # ---------------- SAMPLE REVIEWS ----------------
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("<div class='section-header'>📝 Sample Reviews per Sentiment</div>", unsafe_allow_html=True)

    def truncate(text, max_len=120):
        return text if len(text) <= max_len else text[:max_len] + "..."

    for sentiment in ["Positive", "Neutral", "Negative"]:
        st.write(f"### {sentiment} Reviews")
        subset = df[df["Sentiment"] == sentiment][TEXT_COLUMN]

        if subset.empty:
            st.write("No reviews available.")
        else:
            samples = subset.sample(n=min(3, len(subset)), random_state=42)
            for review in samples:
                st.write("-", truncate(review))

    st.markdown("</div>", unsafe_allow_html=True)

    # ---------------- KEYWORDS ----------------
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("<div class='section-header'>❌ Common Issues from Negative Reviews</div>", unsafe_allow_html=True)

    negative_reviews = df[df["Sentiment"] == "Negative"][TEXT_COLUMN]

    words = []
    for review in negative_reviews:
        words.extend(re.findall(r"\b[a-z]{4,}\b", review.lower()))

    common_words = Counter(words).most_common(10)

    if common_words:
        st.table(pd.DataFrame(common_words, columns=["Keyword", "Frequency"]))
    else:
        st.write("No common negative keywords found.")

    st.markdown("</div>", unsafe_allow_html=True)

    # ---------------- MODEL INFO ----------------
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("<div class='section-header'>⚙️ Model Information</div>", unsafe_allow_html=True)

    st.info(
        "This system uses a TF-IDF + Logistic Regression model with class balancing "
        "and confidence-aware prediction, optimized for large-scale e-commerce reviews."
    )

    st.markdown("</div>", unsafe_allow_html=True)

else:
    st.info("👈 Upload a CSV file to begin analysis.")

# ---------------- FOOTER ----------------
st.markdown("""
<hr style="border:1px solid #bbf7d0; margin-top:40px;">
<p style="text-align:center; color:#6b7280; font-size:14px;">
Text2Sentiment • E-commerce Review Analytics
</p>
""", unsafe_allow_html=True)
