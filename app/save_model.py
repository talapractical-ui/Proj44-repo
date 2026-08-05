import joblib
import pandas as pd

from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv(
    "data/training.1600000.processed.noemoticon.csv",
    encoding="latin-1",
    header=None
)

# Keep only sentiment and text
df = df[[0, 5]]
df.columns = ["sentiment", "text"]

# Convert labels
df["sentiment"] = df["sentiment"].replace({
    0: "Negative",
    4: "Positive"
})

# Smaller sample for faster training
df = df.sample(n=5000, random_state=42)

# Load embedding model
embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

print("Generating embeddings...")

embeddings = embedding_model.encode(
    df["text"].tolist(),
    show_progress_bar=True
)

# Train model
X_train, X_test, y_train, y_test = train_test_split(
    embeddings,
    df["sentiment"],
    test_size=0.2,
    random_state=42
)

classifier = LogisticRegression(max_iter=1000)
classifier.fit(X_train, y_train)

# Save classifier
joblib.dump(classifier, "sentiment_model.pkl")

print("Model saved as sentiment_model.pkl")