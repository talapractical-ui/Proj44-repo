import joblib
from sentence_transformers import SentenceTransformer
from sqlalchemy.orm import Session

from db import engine
from models import SentimentPrediction

# Load the saved classifier
classifier = joblib.load("sentiment_model.pkl")

# Load the embedding model
embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def predict_sentiment(text):
    embedding = embedding_model.encode([text])
    prediction = classifier.predict(embedding)[0]
    return prediction


if __name__ == "__main__":
    text = input("Enter text: ")

    sentiment = predict_sentiment(text)

    print(f"\nPredicted Sentiment: {sentiment}")

    with Session(engine) as session:
        new_prediction = SentimentPrediction(
            input_text=text,
            predicted_sentiment=sentiment,
            prediction_score=1.0
        )

        session.add(new_prediction)
        session.commit()

    print("Prediction saved to database!")