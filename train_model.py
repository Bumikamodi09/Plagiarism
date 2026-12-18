import ast
import io
import keyword
import math
import os
import random
import tokenize
from difflib import SequenceMatcher

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

MODEL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "random_forest_model.joblib")

PROGRAMS = {
    "sum": """numbers = [1, 2, 3]\ntotal = 0\nfor number in numbers:\n    total += number\nprint(total)""",
    "maximum": """numbers = [4, 8, 2]\nmaximum = numbers[0]\nfor number in numbers:\n    if number > maximum:\n        maximum = number\nprint(maximum)""",
    "factorial": """n = 5\nresult = 1\nfor number in range(1, n + 1):\n    result *= number\nprint(result)""",
    "fibonacci": """n = 6\na, b = 0, 1\nfor _ in range(n):\n    print(a)\n    a, b = b, a + b""",
    "reverse": """word = 'hello'\nreversed_word = word[::-1]\nprint(reversed_word)""",
    "palindrome": """word = 'level'\nif word == word[::-1]:\n    print('yes')\nelse:\n    print('no')""",
    "even": """numbers = [1, 2, 3, 4]\nfor number in numbers:\n    if number % 2 == 0:\n        print(number)""",
    "vowels": """word = 'education'\ncount = 0\nfor char in word:\n    if char.lower() in 'aeiou':\n        count += 1\nprint(count)""",
    "prime": """n = 13\nis_prime = True\nfor divisor in range(2, n):\n    if n % divisor == 0:\n        is_prime = False\n        break\nprint(is_prime)""",
    "sort": """numbers = [4, 1, 3, 2]\nnumbers.sort()\nprint(numbers)""",
}


def make_tokens(code):
    output = []
    stream = tokenize.generate_tokens(io.StringIO(code).readline)
    ignored = {tokenize.ENCODING, tokenize.NL, tokenize.NEWLINE,
               tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER,
               tokenize.COMMENT}
    for tok in stream:
        if tok.type in ignored:
            continue
        if tok.type == tokenize.NAME:
            output.append(tok.string if keyword.iskeyword(tok.string) else "IDENTIFIER")
        elif tok.type in (tokenize.NUMBER, tokenize.STRING):
            output.append("LITERAL")
        else:
            output.append(tok.string)
    return output


def ast_counts(code):
    counts = {}
    for node in ast.walk(ast.parse(code)):
        name = type(node).__name__
        counts[name] = counts.get(name, 0) + 1
    return counts


def cosine_counts(a, b):
    ca, cb = ast_counts(a), ast_counts(b)
    keys = set(ca) | set(cb)
    va = [ca.get(k, 0) for k in keys]
    vb = [cb.get(k, 0) for k in keys]
    dot = sum(x * y for x, y in zip(va, vb))
    ma = math.sqrt(sum(x*x for x in va))
    mb = math.sqrt(sum(y*y for y in vb))
    return dot / (ma * mb) if ma and mb else 0.0


def extract_features(code1, code2):
    t1, t2 = make_tokens(code1), make_tokens(code2)
    s1, s2 = set(t1), set(t2)
    jaccard = len(s1 & s2) / len(s1 | s2) if (s1 | s2) else 1.0
    sequence = SequenceMatcher(None, t1, t2).ratio()
    length_ratio = min(len(t1), len(t2)) / max(len(t1), len(t2)) if max(len(t1), len(t2)) else 1.0
    structure = cosine_counts(code1, code2)
    return [jaccard, structure, sequence, length_ratio]


def build_examples():
    # Create labelled examples: same-task variants (1), different tasks (0).
    rng = random.Random(42)
    rows = []
    names = list(PROGRAMS)

    for task, original in PROGRAMS.items():
        # Same-task versions: formatting/comments and identifier renaming.
        for i in range(12):
            variant = original
            replacements = [
                ("numbers", f"items{i}"), ("number", f"value{i}"),
                ("total", f"answer{i}"), ("maximum", f"largest{i}"),
                ("result", f"output{i}"), ("word", f"text{i}"),
                ("count", f"counter{i}"), ("is_prime", f"prime_flag{i}"),
                ("divisor", f"factor{i}"), ("reversed_word", f"backwards{i}"),
            ]
            old, new = replacements[i % len(replacements)]
            variant = variant.replace(old, new)
            if i % 2 == 0:
                variant = "# example variation\n" + variant.replace("\n", "\n\n")
            rows.append((original, variant, 1))

        # Different-task pairs, labelled negative using distinct task definitions.
        for other in names:
            if other != task:
                rows.append((original, PROGRAMS[other], 0))

    rng.shuffle(rows)
    return rows


def train():
    rows = build_examples()
    X = [extract_features(a, b) for a, b, _ in rows]
    y = [label for _, _, label in rows]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = RandomForestClassifier(
        n_estimators=200, max_depth=8, random_state=42,
        class_weight="balanced"
    )
    model.fit(X_train, y_train)
    accuracy = accuracy_score(y_test, model.predict(X_test))
    joblib.dump(model, MODEL_FILE)
    print(f"Random Forest model saved to {MODEL_FILE}")
    print(f"Example holdout accuracy: {accuracy:.2%}")
    print("Note: this score is only on the bundled synthetic teaching examples.")


if __name__ == "__main__":
    train()
