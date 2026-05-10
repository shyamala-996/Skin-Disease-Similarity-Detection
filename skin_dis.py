'''
Skin Disease Similarity Detection
Objective
Identify skin disease based on similar patient cases.
Requirements
    Patient symptom dataset
    Image feature extraction
    Similarity matching
    Disease prediction
    Doctor report generation
'''

# Patient Symptom Dataset Creation
import pandas as pd

data = {
    "patient_id": [1, 2, 3, 4, 5],
    "symptom": [
        "itching red rash",
        "dry skin patches",
        "swelling and redness",
        "skin peeling",
        "dark circular spots"
    ],
    "disease": [
        "Eczema",
        "Psoriasis",
        "Allergy",
        "Fungal Infection",
        "Ringworm"
    ]
}

df = pd.DataFrame(data)

df.to_csv("skin_disease_dataset.csv", index=False)

print("Dataset Created Successfully")
print(df)

# NLP Symptom Text Preprocessing
import pandas as pd
import re

# -----------------------------------
# Load Dataset
# -----------------------------------
data = pd.read_csv("skin_disease_dataset.csv")

# -----------------------------------
# Clean Function
# -----------------------------------
def clean_text(text):

    text = text.lower()

    text = re.sub(r'[^a-zA-Z ]', '', text)

    return text

# -----------------------------------
# Apply Cleaning
# -----------------------------------
data['cleaned_symptom'] = data[
    'symptom'
].apply(clean_text)

print(data)

# Image Feature Extraction
import cv2
import numpy as np

# -----------------------------------
# Load Image
# -----------------------------------
image = cv2.imread(
    r"E:\Shyam\Training\DS-1\Workout\linear_reg\K-Nearest\skin_image.png"
)

# -----------------------------------
# Resize Image
# -----------------------------------
image = cv2.resize(image, (200, 200))

# -----------------------------------
# Convert to Grayscale
# -----------------------------------
gray = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2GRAY
)

# -----------------------------------
# Extract Features
# -----------------------------------
features = gray.flatten()

print("Feature Vector Size:", len(features))

# Similarity Matching System
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------------
# Load Dataset
# -----------------------------------
data = pd.read_csv("skin_disease_dataset.csv")

# -----------------------------------
# TF-IDF Vectorization
# -----------------------------------
vectorizer = TfidfVectorizer()

vectors = vectorizer.fit_transform(
    data['symptom']
)

# -----------------------------------
# User Input
# -----------------------------------
user_symptom = input(
    "Enter Patient Symptoms: "
)

# -----------------------------------
# Convert Input
# -----------------------------------
user_vector = vectorizer.transform(
    [user_symptom]
)

# -----------------------------------
# Similarity Score
# -----------------------------------
similarity = cosine_similarity(
    user_vector,
    vectors
)

# -----------------------------------
# Best Match
# -----------------------------------
best_match = similarity.argmax()

print("\nMost Similar Disease:")

print(
    data.iloc[best_match]['disease']
)

# Disease Prediction System
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.naive_bayes import MultinomialNB

# -----------------------------------
# Load Dataset
# -----------------------------------
data = pd.read_csv("skin_disease_dataset.csv")

# -----------------------------------
# Features and Labels
# -----------------------------------
X = data['symptom']

y = data['disease']

# -----------------------------------
# Vectorization
# -----------------------------------
vectorizer = TfidfVectorizer()

X_vectorized = vectorizer.fit_transform(X)

# -----------------------------------
# Train Model
# -----------------------------------
model = MultinomialNB()

model.fit(X_vectorized, y)

# -----------------------------------
# User Input
# -----------------------------------
symptom = input(
    "Enter Patient Symptoms: "
)

# -----------------------------------
# Prediction
# -----------------------------------
input_vector = vectorizer.transform(
    [symptom]
)

prediction = model.predict(
    input_vector
)[0]

print("\nPredicted Disease:")

print(prediction)

# Doctor Report Generation
from fpdf import FPDF

# -----------------------------------
# Sample Patient Data
# -----------------------------------
patient_name = input("Enter Patient Name: ")

symptoms = input("Enter Symptoms: ")

predicted_disease = input(
    "Enter Predicted Disease: "
)

# -----------------------------------
# Create PDF
# -----------------------------------
pdf = FPDF()

pdf.add_page()

pdf.set_font("Arial", size=16)

pdf.cell(
    200,
    10,
    txt="Skin Disease Doctor Report",
    ln=True,
    align='C'
)

pdf.ln(10)

pdf.set_font("Arial", size=12)

pdf.cell(
    200,
    10,
    txt=f"Patient Name: {patient_name}",
    ln=True
)

pdf.cell(
    200,
    10,
    txt=f"Symptoms: {symptoms}",
    ln=True
)

pdf.cell(
    200,
    10,
    txt=f"Predicted Disease: {predicted_disease}",
    ln=True
)

# -----------------------------------
# Save PDF
# -----------------------------------
pdf.output("doctor_report.pdf")

print("\nDoctor Report Generated")

# Real-Time Similar Disease Detection
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.naive_bayes import MultinomialNB

# -----------------------------------
# Load Dataset
# -----------------------------------
data = pd.read_csv("skin_disease_dataset.csv")

# -----------------------------------
# Features and Labels
# -----------------------------------
X = data['symptom']

y = data['disease']

# -----------------------------------
# Vectorization
# -----------------------------------
vectorizer = TfidfVectorizer()

X_vectorized = vectorizer.fit_transform(X)

# -----------------------------------
# Train Model
# -----------------------------------
model = MultinomialNB()

model.fit(X_vectorized, y)

# -----------------------------------
# User Input
# -----------------------------------
symptom = input(
    "Enter Patient Symptoms: "
)

# -----------------------------------
# Prediction
# -----------------------------------
input_vector = vectorizer.transform(
    [symptom]
)

prediction = model.predict(
    input_vector
)[0]

probability = model.predict_proba(
    input_vector
).max()

# -----------------------------------
# Output
# -----------------------------------
print("\nPredicted Disease:", prediction)

print(
    "Confidence Score:",
    round(probability * 100, 2),
    "%"
)

