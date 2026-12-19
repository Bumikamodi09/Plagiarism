# Code Similarity Analysis with Machine Learning

A beginner-friendly Flask application that compares two Python programs and uses a Random Forest classifier to estimate whether the pair is similar.

## Features
- Interactive page with two Python code editors
- Token similarity using Jaccard similarity
- AST node-count similarity using cosine similarity
- Sequence similarity and code-length ratio
- Random Forest Classifier using scikit-learn
- ML prediction score and readable result category
- Python syntax validation

## How it works
1. Token processing generalizes ordinary identifiers and literal values. Jaccard similarity compares the unique token sets.
2. AST analysis parses each program and compares the frequency of syntax-tree node types with cosine similarity.
3. Feature extraction creates four numbers: token Jaccard similarity, AST cosine similarity, token-sequence similarity, and token-count ratio.
4. A Random Forest Classifier predicts the probability of the `similar` class. The displayed ML score is that probability.
