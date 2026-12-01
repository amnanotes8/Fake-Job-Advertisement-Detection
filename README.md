# Fake Job Advertisement Detection Using Machine Learning

## Project Overview
This project uses Machine Learning to detect fake and genuine job advertisements by analyzing their text.

## Dataset
- Total Records: 17,880
- Genuine Jobs: 17,014
- Fake Jobs: 866

## Technologies Used
- Python
- Pandas
- Scikit-learn
- TF-IDF
- Logistic Regression
- Streamlit

## Features
- Fake and genuine job prediction
- Prediction confidence percentage
- Dataset statistics
- Fake vs Genuine visualization
- Prediction history
- Clear prediction history option

## Model Performance
- Algorithm: Logistic Regression
- Accuracy: 96.76%

## How to Run
1. Install the required libraries:
   `pip install -r requirements.txt`
2. Run the application:
   `streamlit run app.py`

## Project Files
- `main.py` – Model training and preprocessing
- `app.py` – Streamlit web application
- `fake_job_postings.csv` – Dataset
- `fake_job_model.pkl` – Trained model
- `tfidf_vectorizer.pkl` – TF-IDF vectorizer
- `requirements.txt` – Required libraries

## Conclusion
This project helps identify potentially fraudulent job advertisements using Machine Learning.