
import pandas as pd
from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit
from sklearn.linear_model import LogisticRegression

from feature_extraction import create_vectorizer

import joblib
from evaluate import evaluate_model



BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "news_dataset.csv"



def load_dataset():

    df = pd.read_csv(DATA_PATH)

    X = df["content"]
    y = df["label"]
    groups = df["group_id"]

    return X, y, groups



def split_dataset(X, y, groups):

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups=groups)
    )

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    return X_train, X_test, y_train, y_test



def extract_features(X_train, X_test):

    vectorizer = create_vectorizer()

    X_train_tfidf = vectorizer.fit_transform(X_train)

    X_test_tfidf = vectorizer.transform(X_test)

    return X_train_tfidf, X_test_tfidf, vectorizer



def train_model(X_train_tfidf, y_train):

    model = LogisticRegression(
        max_iter=1000,
        random_state=42
    )

    model.fit(X_train_tfidf, y_train)

    return model





def main():

    print("\nLoading dataset...")

    X, y, groups = load_dataset()

    print("Total records:", len(X))

    print("\nSplitting dataset...")

    X_train, X_test, y_train, y_test = split_dataset(
        X, y, groups
    )

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    print("\nApplying TF-IDF...")

    X_train_tfidf, X_test_tfidf, vectorizer = extract_features(
        X_train, X_test
    )

    print("Training feature shape:", X_train_tfidf.shape)
    print("Testing feature shape:", X_test_tfidf.shape)

    print("\nTraining Logistic Regression...")

    model = train_model(X_train_tfidf, y_train)

    # Save model and vectorizer
    MODEL_DIR = BASE_DIR / "models"
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_DIR / "logistic_regression.pkl")
    joblib.dump(vectorizer, MODEL_DIR / "tfidf_vectorizer.pkl")

    print("\nModel and vectorizer saved successfully!")

    # Evaluate model
    evaluate_model(model, X_test_tfidf, y_test)

    print("\n===== MODEL TRAINING SUMMARY =====")
    print("Algorithm: Logistic Regression")
    print("Training completed successfully!")
    print("Number of TF-IDF features:",
          len(vectorizer.get_feature_names_out()))

    print("\nModel training and evaluation completed!")


if __name__ == "__main__":
    main()
