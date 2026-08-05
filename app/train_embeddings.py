import pandas as pd

from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load dataset
df = pd.read_csv(
    "data/training.1600000.processed.noemoticon.csv",
    encoding="latin-1",
    header=None
)

# Keep only sentiment and text columns
df = df[[0, 5]]
df.columns = ["sentiment", "text"]

# Convert labels
df["sentiment"] = df["sentiment"].replace({
    0: "Negative",
    4: "Positive"
})

# Use a smaller sample for faster training
df = df.sample(n=5000, random_state=42)

# Load embedding model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

print("Generating embeddings...")

embeddings = model.encode(
    df["text"].tolist(),
    show_progress_bar=True
)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    embeddings,
    df["sentiment"],
    test_size=0.2,
    random_state=42
)

# Train classifier
classifier = LogisticRegression(max_iter=1000)

classifier.fit(X_train, y_train)

# Predict
predictions = classifier.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, predictions))
print("\nClassification Report")
print(classification_report(y_test, predictions))
print("Confusion Matrix")
print(confusion_matrix(y_test, predictions))