"""Pure prediction helpers shared by the app and regression tests."""
import numpy as np
import pandas as pd

FEATURES = ["variance", "skewness", "curtosis", "entropy"]

def validate(values):
    if list(values) != FEATURES:
        raise ValueError("Use the four fields in model order.")
    try:
        row = pd.DataFrame([values], dtype=float)
    except (ValueError, TypeError, OverflowError):
        raise ValueError("Enter four numbers.") from None
    if not np.isfinite(row.values).all():
        raise ValueError("All four numbers must be finite.")
    return row

def outside_training_range(row, bundle):
    return [c for c in FEATURES if not bundle['minimum'][c] <= row.at[0,c] <= bundle['maximum'][c]]

def predict_with_explanation(row, bundle):
    model = bundle['pipeline']
    if list(model.feature_names_in_) != FEATURES or list(row.columns) != FEATURES:
        raise ValueError("Model input names do not match the four measurements.")
    label = int(model.predict(row)[0])
    index = list(model.classes_).index(label)
    score = float(model.predict_proba(row)[0,index])
    changes = {}
    for c in FEATURES:
        alternative = row.copy()
        alternative[c] = bundle['median'][c]
        changes[c] = score - float(model.predict_proba(alternative)[0,index])
    return label, score, changes
