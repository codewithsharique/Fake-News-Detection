
from sklearn.feature_extraction.text import TfidfVectorizer

from preprocessing import clean_text


def create_vectorizer():
    """
    Create a TF-IDF vectorizer for news text.
    """

    vectorizer = TfidfVectorizer(
        preprocessor=clean_text,
        lowercase=False,
        max_features=50000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True
    )

    return vectorizer
