# CodeCheck - Flask Code Similarity Analyzer with Random Forest

A beginner-friendly Flask application that compares two Python programs and uses a Random Forest classifier to estimate whether the pair is similar.

## Features
- Interactive page with two Python code editors
- Token similarity using Jaccard similarity
- AST node-count similarity using cosine similarity
- Sequence similarity and code-length ratio
- Random Forest Classifier using scikit-learn
- ML prediction score and readable result category
- Python syntax validation

## Requirements
- Python 3.9 or newer
- Flask, scikit-learn and joblib (installed from requirements.txt)

## Run on Windows
Open a terminal in this project folder and run:

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:5000/ in your browser.

The first run automatically trains and saves `random_forest_model.joblib`. The app loads that saved model on later runs. To retrain it, delete that file and run `python app.py` again.

## How it works
1. Token processing generalizes ordinary identifiers and literal values. Jaccard similarity compares the unique token sets.
2. AST analysis parses each program and compares the frequency of syntax-tree node types with cosine similarity.
3. Feature extraction creates four numbers: token Jaccard similarity, AST cosine similarity, token-sequence similarity, and token-count ratio.
4. A Random Forest Classifier predicts the probability of the `similar` class. The displayed ML score is that probability.

## Training data limitation
`train_model.py` creates labelled teaching examples from a small set of code tasks. Positive examples are identifier/formatting variants of the same task; negative examples are pairs from different tasks. These are synthetic examples, not a real-world plagiarism dataset. The model can learn the patterns in these examples and may not generalize to unseen code or more sophisticated rewrites. The holdout accuracy printed during training is only an internal check on this small synthetic dataset, not evidence of real-world performance. For a serious plagiarism detector, replace these examples with a larger, diverse, human-labelled dataset and evaluate using a split that keeps related source programs separate.

## Important
This is an educational prototype. A high score does not prove plagiarism. Two independent solutions to a common programming task can be similar, and two copied programs can look different after substantial rewriting.
