from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from data import load_data
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import make_scorer, recall_score, precision_score, f1_score
import numpy as np
import pandas as pd


def create_nb_pipeline(k):

    return Pipeline([

        ("feature_selection", SelectKBest(f_classif, k=k)),
        ("scaler", StandardScaler()),
        ("classifier", GaussianNB())
    ])



if __name__ == "__main__":

    XTrain, XTest, yTrain, yTest = load_data()

    feature_counts = [30, 15, 10, 5]


    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, pos_label=0),
        "recall": make_scorer(recall_score, pos_label=0),
        "f1": make_scorer(f1_score, pos_label=0),
        "specificity": make_scorer(recall_score, pos_label=1)
    }



    rows = []

    for k in feature_counts:
        model = create_nb_pipeline(k)
        results = cross_validate(model, XTrain, yTrain, cv=cv, scoring=scoring)
        rows.append({
            "features": k,
            "accuracy": np.mean(results["test_accuracy"]),
            "precision": np.mean(results["test_precision"]),
            "recall": np.mean(results["test_recall"]),
            "f1": np.mean(results["test_f1"]),
            "specificity": np.mean(results["test_specificity"])
        })

    results_df = pd.DataFrame(rows)
    print(results_df.round(4).to_string(index=False)) 
    results_df.to_csv("experiments/naive_bayes_results.csv", index=False) 


