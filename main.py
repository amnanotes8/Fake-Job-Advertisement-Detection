import matplotlib.pyplot as plt
import pandas as pd

# Load cleaned dataset
df = pd.read_csv("fake_job_postings.csv")

# Display dataset information
print("Dataset Shape:", df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nFirst 5 Rows:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nFraudulent Column Distribution:")
print(df["fraudulent"].value_counts())
# Dataset Visualization

job_counts = df["fraudulent"].value_counts()

# Bar Chart
plt.figure(figsize=(6, 4))
plt.bar(["Genuine Jobs", "Fake Jobs"], job_counts.sort_index())
plt.title("Genuine vs Fake Job Advertisements")
plt.xlabel("Job Type")
plt.ylabel("Number of Jobs")
plt.savefig("job_distribution_bar.png")
plt.show()

# Pie Chart
plt.figure(figsize=(6, 6))
plt.pie(
    job_counts.sort_index(),
    labels=["Genuine Jobs", "Fake Jobs"],
    autopct="%1.1f%%",
    startangle=90
)
plt.title("Job Advertisement Distribution")
plt.savefig("job_distribution_pie.png")
plt.show()

print("\nDataset Information:")
print(df.info())


# Step 2: Text Data Preparation

# Select important text columns
text_columns = [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits"
]

# Handle missing values in selected columns
for col in text_columns:
    df[col] = df[col].fillna("")

# Combine all text columns into one column
df["job_text"] = df[text_columns].agg(" ".join, axis=1)

# Remove extra spaces
df["job_text"] = df["job_text"].str.strip()

# Separate input and target
X = df["job_text"]
y = df["fraudulent"]

# Check prepared data
print("\nPrepared Job Advertisement:")
print(df[["job_text", "fraudulent"]].head())

print("\nEmpty Text Records:", (X == "").sum())

print("\nInput Shape:", X.shape)
print("Target Shape:", y.shape)

# Step 3: Split Data and Apply TF-IDF

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

# Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Convert text into numerical values
tfidf = TfidfVectorizer(max_features=5000, stop_words="english")

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# Display the results
print("\nTraining Data Shape:", X_train_tfidf.shape)
print("Testing Data Shape:", X_test_tfidf.shape)
# Step 4: Train Machine Learning Model

from sklearn.linear_model import LogisticRegression

# Create the model
model = LogisticRegression(class_weight="balanced", max_iter=1000)

# Train the model
model.fit(X_train_tfidf, y_train)

print("\nModel Training Completed Successfully!")
# Step 5: Evaluate the Model

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Make predictions
y_pred = model.predict(X_test_tfidf)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy)

# Display classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Display confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
# Step 6: Save the Model

import pickle

# Save trained model
with open("fake_job_model.pkl", "wb") as file:
    pickle.dump(model, file)

# Save TF-IDF vectorizer
with open("tfidf_vectorizer.pkl", "wb") as file:
    pickle.dump(tfidf, file)

print("\nModel and Vectorizer Saved Successfully!")
# Step 7: Test Prediction with New Job Advertisement

# Take job advertisement from user
job_ad = input("\nEnter Job Advertisement: ")

if job_ad.strip() == "":
    print("Please enter a valid job advertisement.")

else:
    # Convert advertisement into TF-IDF features
    job_tfidf = tfidf.transform([job_ad])

    # Predict the result
    prediction = model.predict(job_tfidf)

    if prediction[0] == 1:
        print("\nResult: Fake Job Advertisement")
    else:
        print("\nResult: Genuine Job Advertisement")