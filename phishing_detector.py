import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

import matplotlib.pyplot as plt
import seaborn as sns


# Load Dataset
data = pd.read_csv("emails.csv")

# Features and Labels
X = data["text"]
y = data["label"]

# Convert Text to Numerical Features
vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(X)

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train Model
model = MultinomialNB()

model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:")
print(round(accuracy * 100, 2), "%")

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

# Plot Matrix
plt.figure(figsize=(5,4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.show()

# Custom Email Testing
while True:

    email = input("\nEnter Email Text: ")

    email_vector = vectorizer.transform([email])

    prediction = model.predict(email_vector)

    if prediction[0] == "phishing":

        print("Result: PHISHING EMAIL")

    else:

        print("Result: SAFE EMAIL")

    choice = input("Check another email? (y/n): ")

    if choice.lower() != "y":
        break