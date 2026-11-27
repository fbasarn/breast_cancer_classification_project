import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import make_scorer, recall_score, precision_score, f1_score

from data import load_data

# Settings from the proposal
K_VALUES = [30, 15, 10, 5]          # number of features to keep
MAX_DEPTHS = [3, 5, None]           # None = unrestricted depth


def create_decision_tree_pipeline(k, max_depth=5, random_state=42):
    """Feature selection + decision tree. No scaler: trees don't need one."""
    return Pipeline([
        ("feature_selection", SelectKBest(f_classif, k=k)),
        ("classifier", DecisionTreeClassifier(
            max_depth=max_depth,
            random_state=random_state
        ))
    ])


# In sklearn's breast cancer data: 0 = malignant, 1 = benign.
# So "sensitivity" = recall of class 0, "specificity" = recall of class 1.
scoring = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, pos_label=0),
    "recall": make_scorer(recall_score, pos_label=0),        # sensitivity
    "f1": make_scorer(f1_score, pos_label=0),
    "specificity": make_scorer(recall_score, pos_label=1),
}


def run_experiments(XTrain, yTrain):
    """Cross-validate every (k, max_depth) combination on the TRAINING data only."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows = []

    for k in K_VALUES:
        for depth in MAX_DEPTHS:
            model = create_decision_tree_pipeline(k, max_depth=depth)
            results = cross_validate(model, XTrain, yTrain, cv=cv, scoring=scoring)
            rows.append({
                "features": k,
                "max_depth": "None" if depth is None else depth,
                "accuracy": np.mean(results["test_accuracy"]),
                "precision": np.mean(results["test_precision"]),
                "recall": np.mean(results["test_recall"]),
                "f1": np.mean(results["test_f1"]),
                "specificity": np.mean(results["test_specificity"]),
            })

    return pd.DataFrame(rows)


def get_selected_features(model, feature_names):
    """After model.fit(), return which features SelectKBest kept."""
    mask = model.named_steps["feature_selection"].get_support()
    return np.array(feature_names)[mask]


def get_feature_importances(model, feature_names):
    """After model.fit(), return the tree's importance for each kept feature."""
    selected = get_selected_features(model, feature_names)
    importances = model.named_steps["classifier"].feature_importances_
    return pd.Series(importances, index=selected).sort_values(ascending=False)


if __name__ == "__main__":
    XTrain, XTest, yTrain, yTest = load_data()

    results_df = run_experiments(XTrain, yTrain)
    print(results_df.round(4).to_string(index=False))

    results_df.to_csv("experiments/decision_tree_results.csv", index=False)
