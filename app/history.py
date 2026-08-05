from sqlalchemy.orm import Session

from db import engine
from models import SentimentPrediction


with Session(engine) as session:
    predictions = session.query(SentimentPrediction).all()

    print("\nPrediction History")
    print("=" * 50)

    if not predictions:
        print("No predictions found.")
    else:
        for p in predictions:
            print(f"ID: {p.id}")
            print(f"Text: {p.input_text}")
            print(f"Sentiment: {p.predicted_sentiment}")
            print(f"Score: {p.prediction_score}")
            print(f"Created: {p.created_at}")
            print("-" * 50)