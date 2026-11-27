from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.neighbors import KNeighborsClassifier
from data import load_data
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import make_scorer, recall_score, precision_score, f1_score
import numpy as np
import pandas as pd

XTrain, XTest, yTrain, yTest = load_data()

def create_pipeline(k, neighbors):
    return Pipeline([
        ("feature_selection", SelectKBest(f_classif, k=k)),
        ("scaler", StandardScaler()),
        ("classifier", KNeighborsClassifier(n_neighbors=neighbors))
    ])

if __name__ == "__main__":

    # NOTE: I tested each model separately (3, 5, and 9 neighbours) that's why 3 and 5 are commented out 

    #create model using create_pipeline(30 features, 5 nearest neighbours) 
    # model = create_pipeline(30,5)

    #create model using create_pipeline(30 features, 3 nearest neighbours) 
    # model = create_pipeline(30,3)

    #create model using create_pipeline(30 features, 9 nearest neighbours) 
    # model = create_pipeline(30,9)

    #cross validation: 5 folds, random samples for each fold 
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    #needed for cross_validate because it needs performance measure for each fold
    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, pos_label=0),
        "recall": make_scorer(recall_score, pos_label=0),
        "f1": make_scorer(f1_score, pos_label=0),
        "specificity": make_scorer(recall_score, pos_label=1)
    }

    all_results = []

    for features in [5, 10, 15, 30]:
        for neighbours in [3, 5, 9]:
            model = create_pipeline(features, neighbours)
            results = cross_validate(estimator=model, X=XTrain, y=yTrain, cv=cv, scoring=scoring)
            all_results.append({
                "features": features,
                "neighbours": neighbours,
                "Mean accuracy": np.mean(results["test_accuracy"]),
                "Mean precision": np.mean(results["test_precision"]),
                "Mean recall": np.mean(results["test_recall"]),
                "Mean f1": np.mean(results["test_f1"]),
                "Mean specificity": np.mean(results["test_specificity"]),
            })

    df = pd.DataFrame(all_results)
    print(df)

    df.to_csv("experiments/knn_results.csv", index=False)
            # print(f"\nFeatures: {features}, Neighbours: {neighbours}")
            # print("Mean accuracy: ", np.mean(results["test_accuracy"]))
            # print("Mean precision: ", np.mean(results["test_precision"]))
            # print("Mean recall: ", np.mean(results["test_recall"]))
            # print("Mean f1: ", np.mean(results["test_f1"]))
            # print("Mean specificity: ", np.mean(results["test_specificity"]))
    # results = cross_validate(estimator=model, X=XTrain, y=yTrain, cv=cv, scoring=scoring)

    # NOTE: I stored the data for each model in a table in google docs (for comaprison)
    # print(results)
    # print("Mean accuracy: ", np.mean(results["test_accuracy"]))
    # print("Mean precision: ", np.mean(results["test_precision"]))
    # print("Mean recall: ", np.mean(results["test_recall"]))
    # print("Mean f1: ", np.mean(results["test_f1"]))
    # print("Mean specificity: ", np.mean(results["test_specificity"]))