
import pandas as pd
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

FAKE_PATH = BASE_DIR / "data" / "raw" / "Fake.csv"
TRUE_PATH = BASE_DIR / "data" / "raw" / "True.csv"

OUTPUT_PATH = BASE_DIR / "data" / "processed" / "news_dataset.csv"


def load_data():

    fake_news = pd.read_csv(FAKE_PATH)
    real_news = pd.read_csv(TRUE_PATH)

    fake_news["label"] = 1
    real_news["label"] = 0

    df = pd.concat(
        [fake_news, real_news],
        ignore_index=True
    )

    return df



def clean_data(df):

    df["title"] = df["title"].fillna("").str.strip()
    df["text"] = df["text"].fillna("").str.strip()

    
    df = df[
        (df["title"] != "") |
        (df["text"] != "")
    ].copy()

   
    df["content"] = (
        df["title"] + " " + df["text"]
    ).str.strip()


    df = df.drop_duplicates().copy()

 
    conflicts = df.groupby("content")["label"].nunique()
    conflicts = conflicts[conflicts > 1]

    if len(conflicts) > 0:
        raise ValueError(
            f"Found {len(conflicts)} content groups "
            "with conflicting labels."
        )

    
    df["group_id"] = pd.factorize(
        df["content"],
        sort=True
    )[0]

    return df




def save_data(df):

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(OUTPUT_PATH, index=False)



def main():

    print("\nLoading datasets...")

    df = load_data()

    print("Original dataset shape:", df.shape)

    print("\nCleaning dataset...")

    df = clean_data(df)

    print("\n===== FINAL DATASET SUMMARY =====")

    print("Final dataset shape:", df.shape)

    print("Unique content groups:", df["group_id"].nunique())

    print("Empty titles:", (df["title"] == "").sum())

    print("Empty article texts:", (df["text"] == "").sum())

    print("Empty combined content:", (df["content"] == "").sum())

    print("\nLabel distribution:")
    print(df["label"].value_counts())

    print("\nExact duplicate records:", df.duplicated().sum())

    save_data(df)

    print("\nProcessed dataset saved successfully!")
    print("Saved at:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
