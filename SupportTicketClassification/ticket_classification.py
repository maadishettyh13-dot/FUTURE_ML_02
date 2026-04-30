
import pandas as pd
import re
import string

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

import nltk
from nltk.corpus import stopwords

import matplotlib.pyplot as plt
import seaborn as sns

# Download stopwords
nltk.download('stopwords')

# Load dataset
df = pd.read_csv("dataset/customer_support_tickets.csv")

# Keep only needed columns
df = df[['Ticket Description', 'Ticket Type', 'Ticket Priority']]

# Remove missing values
df.dropna(inplace=True)

# Show first rows
print(df.head())

# Stopwords
stop_words = set(stopwords.words('english'))

# Text cleaning function
def clean_text(text):

    text = str(text).lower()

    text = re.sub(r'\d+', '', text)

    text = text.translate(str.maketrans('', '', string.punctuation))

    words = text.split()

    words = [word for word in words if word not in stop_words]

    return " ".join(words)

# Apply cleaning
df['cleaned_text'] = df['Ticket Description'].apply(clean_text)

# Features
X = df['cleaned_text']

# Labels
y = df['Ticket Type']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ML Pipeline
model = Pipeline([
    ('tfidf', TfidfVectorizer()),
    ('classifier', MultinomialNB())
])

# Train model
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy Score:")
print(accuracy)

# Classification Report
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(8,6))

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')

plt.title("Confusion Matrix")

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.show()

# Sample prediction
sample_ticket = ["My payment failed but amount was deducted"]

prediction = model.predict(sample_ticket)

print("\nPredicted Ticket Type:")
print(prediction[0])
print("\n==============================")
print("PRIORITY PREDICTION MODEL")
print("==============================")

# Priority labels
y_priority = df['Ticket Priority']

# Train-test split
X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(
    X,
    y_priority,
    test_size=0.2,
    random_state=42
)

# Priority model
priority_model = Pipeline([
    ('tfidf', TfidfVectorizer()),
    ('classifier', MultinomialNB())
])

# Train
priority_model.fit(X_train_p, y_train_p)

# Predict
priority_pred = priority_model.predict(X_test_p)

# Accuracy
priority_accuracy = accuracy_score(y_test_p, priority_pred)

print("\nPriority Prediction Accuracy:")
print(priority_accuracy)

# Report
print("\nPriority Classification Report:\n")

print(classification_report(y_test_p, priority_pred))

print("\n==============================")
print("LIVE TICKET PREDICTION")
print("==============================")

# User input
user_ticket = input("Enter your support ticket: ")

# Predict category
prediction = model.predict([user_ticket])

print("\nPredicted Ticket Type:")
print(prediction[0])

# Predict priority
priority_prediction = priority_model.predict([user_ticket])

print("\nPredicted Priority:")
print(priority_prediction[0])