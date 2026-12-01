
import streamlit as st
import pickle
import pandas as pd

st.set_page_config(
    page_title="Fake Job Detection",
    page_icon="🔍",
    layout="centered"
)

# Custom CSS
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #e0f2fe, #ede9fe);
}

h1 {
    color: #312e81;
    text-align: center;
}

h2, h3 {
    color: #4338ca;
}

.stTextArea textarea {
    background-color: white;
    border: 2px solid #818cf8;
    border-radius: 12px;
}

.stButton button {
    background-color: #4f46e5;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 12px;
    font-weight: bold;
}

.stButton button:hover {
    background-color: #3730a3;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# Load Model
with open("fake_job_model.pkl", "rb") as file:
    model = pickle.load(file)

# Load TF-IDF Vectorizer
with open("tfidf_vectorizer.pkl", "rb") as file:
    tfidf = pickle.load(file)

# Load Dataset
df = pd.read_csv("fake_job_postings.csv")

# Dataset Counts
job_counts = df["fraudulent"].value_counts().sort_index()

genuine_count = job_counts.get(0, 0)
fake_count = job_counts.get(1, 0)
total_jobs = len(df)

# Prediction History
if "history" not in st.session_state:
    st.session_state.history = []

# Heading
st.title("🔍 Fake Job Advertisement Detection")

st.markdown(
    "<p style='text-align:center; color:#475569;'>"
    "Check whether a job advertisement is Genuine or Fake using Machine Learning."
    "</p>",
    unsafe_allow_html=True
)

st.divider()

# Job Advertisement Input
st.subheader("📋 Check Your Job Advertisement")

job_ad = st.text_area(
    "Paste your job advertisement below:",
    height=200,
    placeholder="Enter job advertisement here..."
)

# Prediction Button
if st.button("🔎 Check Advertisement", use_container_width=True):

    if job_ad.strip() == "":
        st.warning("Please enter a job advertisement.")

    else:
        # Text Feature Extraction
        job_tfidf = tfidf.transform([job_ad])

        # Prediction
        prediction = model.predict(job_tfidf)

        # Confidence
        probabilities = model.predict_proba(job_tfidf)
        confidence = max(probabilities[0]) * 100

        # Prediction Result
        if prediction[0] == 1:
            result = "Fake"
        else:
            result = "Genuine"

        # Save Prediction in History
        st.session_state.history.append({
            "Job Advertisement": job_ad[:80],
            "Prediction": result,
            "Confidence": f"{confidence:.2f}%"
        })

        # Improved Result Display
        st.subheader("📌 Prediction Result")

        if result == "Fake":
            st.error("⚠️ Fake Job Advertisement")
        else:
            st.success("✅ Genuine Job Advertisement")

        st.metric(
            "Prediction Confidence",
            f"{confidence:.2f}%"
        )

st.divider()

# Dataset Analysis
st.subheader("📊 Dataset Analysis")

chart_data = pd.DataFrame({
    "Job Type": ["Fake Jobs", "Genuine Jobs"],
    "Number of Jobs": [fake_count, genuine_count]
})

st.bar_chart(chart_data.set_index("Job Type"))

st.write("Total Job Advertisements:", total_jobs)

# Dataset Statistics
st.subheader("📈 Dataset Statistics")

col1, col2, col3 = st.columns(3)

col1.metric("Total Jobs", total_jobs)
col2.metric("Genuine Jobs", genuine_count)
col3.metric("Fake Jobs", fake_count)

# Prediction History
st.divider()

st.subheader("📝 Prediction History")

if len(st.session_state.history) > 0:

    history_df = pd.DataFrame(st.session_state.history)

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

    if st.button("Clear Prediction History"):
        st.session_state.history = []
        st.rerun()

else:
    st.info("No predictions made yet.")

st.divider()

# Footer
st.markdown(
    "<p style='text-align:center; color:#475569;'>"
    "Developed using Python | Machine Learning | Streamlit"
    "</p>",
    unsafe_allow_html=True
)
