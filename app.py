from flask import Flask, render_template, request
import ast
import io
import keyword
import math
import os
import tokenize
from difflib import SequenceMatcher

import joblib

app = Flask(__name__)
MODEL_PATH = os.path.join(os.path.dirname(__file__), "random_forest_model.joblib")

# Train the model automatically the first time the app is started.
if not os.path.exists(MODEL_PATH):
    from train_model import train
    train()

model = joblib.load(MODEL_PATH)


def get_tokens(code):
    """Convert Python code into comparable tokens."""
    result = []
    token_stream = tokenize.generate_tokens(io.StringIO(code).readline)
    ignored = (tokenize.ENCODING, tokenize.NL, tokenize.NEWLINE,
               tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER,
               tokenize.COMMENT)

    for token in token_stream:
        if token.type in ignored:
            continue
        if token.type == tokenize.NAME:
            result.append(token.string if keyword.iskeyword(token.string) else "IDENTIFIER")
        elif token.type in (tokenize.NUMBER, tokenize.STRING):
            result.append("LITERAL")
        else:
            result.append(token.string)
    return result


def token_similarity(code1, code2):
    """Jaccard similarity between the sets of code tokens."""
    tokens1, tokens2 = set(get_tokens(code1)), set(get_tokens(code2))
    if not tokens1 and not tokens2:
        return 1.0
    if not tokens1 or not tokens2:
        return 0.0
    return len(tokens1 & tokens2) / len(tokens1 | tokens2)


def get_ast_node_counts(code):
    """Count AST node types, without comparing variable names or values."""
    counts = {}
    for node in ast.walk(ast.parse(code)):
        name = type(node).__name__
        counts[name] = counts.get(name, 0) + 1
    return counts


def ast_similarity(code1, code2):
    """Compare AST node-count vectors with cosine similarity."""
    counts1, counts2 = get_ast_node_counts(code1), get_ast_node_counts(code2)
    all_types = set(counts1) | set(counts2)
    vector1 = [counts1.get(node, 0) for node in all_types]
    vector2 = [counts2.get(node, 0) for node in all_types]
    dot = sum(a * b for a, b in zip(vector1, vector2))
    magnitude1 = math.sqrt(sum(value * value for value in vector1))
    magnitude2 = math.sqrt(sum(value * value for value in vector2))
    if not magnitude1 or not magnitude2:
        return 0.0
    return dot / (magnitude1 * magnitude2)


def extract_ml_features(code1, code2):
    """Create the four numeric features expected by the Random Forest."""
    tokens1, tokens2 = get_tokens(code1), get_tokens(code2)
    set1, set2 = set(tokens1), set(tokens2)
    jaccard = len(set1 & set2) / len(set1 | set2) if (set1 | set2) else 1.0
    structure = ast_similarity(code1, code2)
    sequence = SequenceMatcher(None, tokens1, tokens2).ratio()
    longest = max(len(tokens1), len(tokens2))
    length_ratio = min(len(tokens1), len(tokens2)) / longest if longest else 1.0
    return [jaccard, structure, sequence, length_ratio]


def compare_code(code1, code2):
    token_score = token_similarity(code1, code2)
    structure_score = ast_similarity(code1, code2)
    features = extract_ml_features(code1, code2)

    # Class 1 means "similar" in the model's labelled training examples.
    similar_index = list(model.classes_).index(1)
    ml_probability = float(model.predict_proba([features])[0][similar_index])

    return {
        "token": round(token_score * 100, 2),
        "structure": round(structure_score * 100, 2),
        "ml_score": round(ml_probability * 100, 2),
        "overall": round(ml_probability * 100, 2),
    }


def get_verdict(score):
    if score >= 80:
        return "High similarity", "high"
    if score >= 60:
        return "Moderate similarity", "moderate"
    if score >= 35:
        return "Some similarity", "some"
    return "Low similarity", "low"


@app.route("/", methods=["GET", "POST"])
def index():
    code1 = code2 = ""
    results = verdict = verdict_class = error = None

    if request.method == "POST":
        code1 = request.form.get("code1", "")
        code2 = request.form.get("code2", "")
        if not code1.strip() or not code2.strip():
            error = "Please enter code in both boxes before comparing."
        else:
            try:
                ast.parse(code1)
                ast.parse(code2)
                results = compare_code(code1, code2)
                verdict, verdict_class = get_verdict(results["overall"])
            except SyntaxError as exc:
                error = f"Invalid Python syntax: {exc.msg} (line {exc.lineno or 'unknown'}). Please check your code."
            except (tokenize.TokenError, IndentationError) as exc:
                error = f"Could not read the Python code: {exc}"

    return render_template(
        "index.html", code1=code1, code2=code2, results=results,
        verdict=verdict, verdict_class=verdict_class, error=error
    )


if __name__ == "__main__":
    app.run(debug=True)
