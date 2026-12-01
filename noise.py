import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from data import load_data
from p_measures import calculate_perf_measures
from models.knn import create_pipeline
from models.decision_tree import create_decision_tree_pipeline
from models.naive_bayes import create_nb_pipeline


def add_noise(X, noise_level, feature_stds, seed=42):

    random_range = np.random.default_rng(seed)

    noise = random_range.normal(0, noise_level * feature_stds, size=X.shape)

    return X + noise

def run_noise_exp():

    XTrain, XTest, yTrain, yTest = load_data()

    knn = pd.read_csv("experiments/knn_results.csv")
    nb = pd.read_csv("experiments/naive_bayes_results.csv")
    dt = pd.read_csv("experiments/decision_tree_results.csv")

    knn.columns = knn.columns.str.replace("Mean ", "", regex=False).str.lower()

    knn_best = knn.loc[knn["recall"].idxmax()]
    # print(f"KNN best: {knn_best}")
    nb_best = nb.loc[nb["recall"].idxmax()]
    # print(f"NB best: {nb_best}")
    dt_best = dt.loc[dt["recall"].idxmax()]
    # print(f"DT best: {dt_best}")

    depth = dt_best["max_depth"]

    if pd.isna(depth):
        depth = None
    else:
        depth = int(depth)

    models = {"KNN": create_pipeline(int(knn_best["features"]), int(knn_best["neighbours"])),
              "Naive Bayes": create_nb_pipeline(int(nb_best["features"])),
              "Decision Tree": create_decision_tree_pipeline(int(dt_best["features"]), max_depth=depth)
              }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    noise_levels = [0.0, 0.05, 0.10, 0.20]


    all_results = []

    for model_name, model in models.items():

        for noise_level in noise_levels:

            curr_algo_fold_results = []

            for fold, (train_idx, val_idx) in enumerate(cv.split(XTrain, yTrain)):

                X_fold_train = XTrain[train_idx]
                Y_fold_train = yTrain[train_idx]

                X_fold_val = XTrain[val_idx]
                Y_fold_val = yTrain[val_idx]

                model.fit(X_fold_train, Y_fold_train)

                feature_stds = X_fold_train.std(axis=0)

                X_noisy = add_noise(X_fold_val, noise_level, feature_stds, seed=42 + fold)

                predictions = model.predict(X_noisy)

                accuracy, precision, recall, f1, specificity, confusion = calculate_perf_measures(Y_fold_val, predictions)

                curr_algo_fold_results.append({
                    "accuracy": accuracy,
                    "precision":precision,
                    "recall": recall,
                    "f1": f1,
                    "specificity": specificity

                })

            fold_df = pd.DataFrame(curr_algo_fold_results)

            all_results.append({
                "model": model_name,
                "noise_level": noise_level,
                "accuracy": fold_df["accuracy"].mean(),
                "precision":fold_df["precision"].mean(),
                "recall": fold_df["recall"].mean(),
                "f1": fold_df["f1"].mean(),
                "specificity": fold_df["specificity"].mean()
            })

    results_df = pd.DataFrame(all_results)
    print(results_df.round(4).to_string(index=False))
    results_df.to_csv("experiments/noise_results.csv", index=False)


if __name__ == "__main__":
    run_noise_exp()
