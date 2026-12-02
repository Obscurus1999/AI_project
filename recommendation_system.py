from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier


FEATURE_COLUMNS = ["feature1", "feature2", "feature3"]
DATA_PATH = Path(__file__).with_name("products.csv")
_classifier: KNeighborsClassifier | None = None


def train_model() -> float:
    """Load products.csv, train the classifier, and return its test accuracy."""
    global _classifier

    products = pd.read_csv(DATA_PATH)
    required_columns = FEATURE_COLUMNS + ["label"]
    missing_columns = [column for column in required_columns if column not in products.columns]
    if missing_columns:
        raise ValueError(f"products.csv is missing required columns: {missing_columns}")

    features = products[FEATURE_COLUMNS]
    labels = products["label"]
    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, random_state=42
    )

    _classifier = KNeighborsClassifier()
    _classifier.fit(x_train, y_train)
    predictions = _classifier.predict(x_test)
    return accuracy_score(y_test, predictions)


def recommend(product_features):
    """Predict and return the label for [feature1, feature2, feature3]."""
    global _classifier

    classifier = _classifier
    if classifier is None:
        train_model()
        classifier = _classifier
    if classifier is None:
        raise RuntimeError("The classifier could not be trained.")

    features = np.asarray(product_features, dtype=float)
    if features.shape != (len(FEATURE_COLUMNS),):
        raise ValueError(
            f"product_features must contain exactly {len(FEATURE_COLUMNS)} values."
        )

    feature_row = pd.DataFrame([features], columns=FEATURE_COLUMNS)
    return classifier.predict(feature_row)[0]


if __name__ == "__main__":
    accuracy = train_model()
    print(f"Accuracy: {accuracy:.2%}")

    example_features = np.array([5.1, 3.5, 1.4])
    print(f"Recommended label: {recommend(example_features)}")