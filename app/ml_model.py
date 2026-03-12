import joblib
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris
import logging

logger = logging.getLogger(__name__)

class MLModel:
    def __init__(self):
        self.model = None
        self.model_path = Path("models/model.pkl")
        self.classes = ["setosa", "versicolor", "virginica"]
        self.version = "1.0.0"

    def load_model(self):
        """Load model from disk or train a new one if missing"""
        if self.model_path.exists():
            self.model = joblib.load(self.model_path)
            logger.info("Model loaded successfully.")
        else:
            logger.info("No model found. Training a new model...")
            self._train_and_save()

    def _train_and_save(self):
        """Train a basic Random Forest on Iris data and save it"""
        iris = load_iris()
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.model.fit(iris.data, iris.target)
        
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, self.model_path)
        logger.info("Model trained and saved.")

    def predict(self, features: np.ndarray) -> dict:
        """Make a single prediction with probabilities"""
        if self.model is None:
            raise ValueError("Model is not loaded.")
        
        prediction = self.model.predict(features)[0]
        probabilities = self.model.predict_proba(features)[0]

        return {
            "prediction": int(prediction),
            "species": self.classes[prediction],
            "probability": probabilities.tolist(),
            "confidence": float(max(probabilities))
        }

# Create a global instance
ml_model = MLModel()