# Fake News Detection

A machine learning project that classifies a news article as **real** or **fake**, with a Streamlit web app to try it out.

The model reads the headline and article text, converts them into TF-IDF features, and predicts using Logistic Regression. The app shows the verdict, the probability split between real and fake, and the words that pushed the prediction in each direction.

## Features

- Data loading, cleaning and duplicate removal
- Text preprocessing (lowercasing, removing URLs, HTML tags, numbers and special characters)
- TF-IDF features with unigrams and bigrams
- Logistic Regression classifier
- Leak-free train/test split: identical articles always stay on the same side of the split
- Evaluation report (accuracy, precision, recall, F1, confusion matrix)
- Streamlit app with verdict card, probability bar, key words and sample articles

## Project structure

```
Fake-News-Detection/
├── app/
│   └── app.py                  # Streamlit web app
├── data/
│   ├── raw/                    # Fake.csv and True.csv (add these yourself)
│   └── processed/              # news_dataset.csv (created by data_loader.py)
├── models/                     # saved model and vectorizer (created by train.py)
├── notebooks/
├── reports/                    # evaluation_report.txt (created by train.py)
├── src/
│   ├── data_loader.py          # load, clean and save the dataset
│   ├── preprocessing.py        # text cleaning function
│   ├── feature_extraction.py   # TF-IDF vectorizer
│   ├── train.py                # split, train, save and evaluate
│   └── evaluate.py             # metrics and report
├── requirements.txt
└── test_environment.py         # checks that all libraries are installed
```

## Dataset

The project uses the Fake and Real News dataset, which has two files:

- `Fake.csv` (label 1)
- `True.csv` (label 0)

Place both files in `data/raw/`. Each file needs `title` and `text` columns.

## Setup

1. Create and activate a virtual environment (Windows PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install the libraries:

```powershell
pip install -r requirements.txt
```

3. Check the installation:

```powershell
python test_environment.py
```

## How to run

Run these from the project folder, in this order:

```powershell
python src\data_loader.py     # cleans the raw data and creates data/processed/news_dataset.csv
python src\train.py           # trains the model, saves it to models/, writes reports/evaluation_report.txt
streamlit run app\app.py      # starts the web app
```

The app opens in the browser at `http://localhost:8501`.

## How it works

1. **Data loading and cleaning:** the headline and text are combined into one `content` field. Empty records and exact duplicates are removed, and the script stops with an error if the same content appears with different labels.
2. **Preprocessing:** text is lowercased, and URLs, HTML tags, numbers and special characters are removed.
3. **Features:** TF-IDF with up to 50,000 features, unigrams and bigrams, `min_df=2`, `max_df=0.95` and sublinear term frequency.
4. **Split:** 80% training and 20% testing using `GroupShuffleSplit`, so identical articles never appear in both sets.
5. **Model:** Logistic Regression (`max_iter=1000`).
6. **Evaluation:** accuracy, precision, recall, F1 score and confusion matrix, saved to `reports/evaluation_report.txt`.

## Results

Copy the numbers from `reports/evaluation_report.txt` after training:

| Metric    | Score |
|-----------|-------|
| Accuracy  | 0.9929|
| Precision | 0.9954|
| Recall    | 0.9912|
| F1 score  | 0.9933|

## Limitations

- The dataset comes from a limited set of sources. Many real articles in it start with a news agency tag such as "WASHINGTON (Reuters) -", and the model can learn this source pattern instead of the actual content. Scores on this dataset can therefore look higher than the performance on articles from other sources.
- The model only looks at the words in the text. It does not check facts or sources.
- Results are statistical estimates and are not proof that an article is true or false.
- Very short text gives less reliable predictions.

## Future improvements

- Test the model on news from sources outside this dataset
- Compare other models (Naive Bayes, Linear SVM, Random Forest)
- Remove source tags from the text before training and compare the scores
- Deploy the app online (for example on Streamlit Community Cloud)

## Tech stack

Python, pandas, NumPy, scikit-learn, NLTK, joblib, Streamlit

## Author

SHARIQUE RIYAZ