import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


# read data from CSV files
knn = pd.read_csv("experiments/knn_results.csv")
nb = pd.read_csv("experiments/naive_bayes_results.csv")
dt = pd.read_csv("experiments/decision_tree_results.csv")

# match column names of KNN with DT and NB
knn.columns = knn.columns.str.replace("Mean ", "", regex=False).str.lower()

# performance measures
metrics = ["accuracy", "precision", "recall", "f1", "specificity"]


# compare all 3 models using recall, accuracy and f1 performance measures
def plot_model_comparison():

    # Get the configuration with the highest mean malignant recall for each model 
    knn_best = knn.loc[knn["recall"].idxmax()]
    nb_best = nb.loc[nb["recall"].idxmax()]
    dt_best = dt.loc[dt["recall"].idxmax()]


    models = ["KNN", "Naive Bayes", "Decision Tree"]

    # get accuracy for each model
    accuracy = [knn_best["accuracy"], nb_best["accuracy"], dt_best["accuracy"]]

    # get recall for each model
    recall = [knn_best["recall"], nb_best["recall"], dt_best["recall"]]

    # get f1 for each model
    f1 = [knn_best["f1"], nb_best["f1"], dt_best["f1"]]


    # x-axis positions (0, 1 and 2)
    x = np.arange(len(models))

    # width for each bar
    width = 0.25 

    # creates figure
    plt.figure(figsize=(8,5))

    # create bar for each performance measure
    bar1 = plt.bar(x - width, accuracy, width, label="Accuracy")
    bar2 = plt.bar(x, recall, width, label="Malignant Recall")
    bar3 = plt.bar(x + width, f1, width, label="F1-score")

    # shows percentages for each performance measure
    plt.bar_label(bar1, labels=[f"{v*100:.2f}%" for v in accuracy], padding=3)
    plt.bar_label(bar2, labels=[f"{v*100:.2f}%" for v in recall], padding=3)
    plt.bar_label(bar3, labels=[f"{v*100:.2f}%" for v in f1], padding=3)


    # display name of model 
    plt.xticks(x, models)

    plt.xlabel("Algorithm")
    plt.ylabel("Mean Cross-Validation Score")
    plt.title("Model Performance Comparison")
    plt.ylim(0, 1.5)
    plt.legend()

    plt.tight_layout()

    plt.savefig("plots/models_performance_comparison.png")
    plt.show()


def plot_knn():

    # create 3 plots (one for each neighbour count)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)

    for i, neighbours in enumerate([3,5,9]):

        # get the results for the current neighbour count
        knn_data = knn[knn["neighbours"] == neighbours]

        # plot all 5 perf measures as separate lines
        for metric in metrics:
            axes[i].plot(knn_data["features"], knn_data[metric], marker="o", label=metric.capitalize())

        axes[i].set_title(f"KNN with {neighbours} Neighbours")
        axes[i].set_xlabel("Number of Features")
        axes[i].set_xticks([5, 10, 15, 30])
        axes[i].grid(True)

    axes[0].set_ylabel("Mean Cross-Validation Score")
    axes[0].set_ylim(0.85, 1)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5)
    fig.suptitle("KNN Performance Across Feature Counts and Neighbours", y=1.05)

    plt.tight_layout()
    plt.savefig("plots/knn_performance.png", bbox_inches="tight")
    plt.show()

def plot_decision_tree():

    # same idea as knn but depths insetad of neighbours


    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)

    for i, depth in enumerate([3,5,None]):

        if depth is None:
            dt_data = dt[dt["max_depth"].isna()]

        else:
            dt_data = dt[dt["max_depth"] == depth]

        for metric in metrics:
            axes[i].plot(dt_data["features"], dt_data[metric], marker="o", label=metric.capitalize())

        axes[i].set_title(f"Decision Tree with depth {depth}")
        axes[i].set_xlabel("Number of Features")
        axes[i].set_xticks([5, 10, 15, 30])
        axes[i].grid(True)

    axes[0].set_ylabel("Mean Cross-Validation Score")
    axes[0].set_ylim(0.85, 1)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5)
    fig.suptitle("Decision Tree Performance Across Feature Counts and Depths", y=1.05)

    plt.tight_layout()
    plt.savefig("plots/dt_performance.png", bbox_inches="tight")
    plt.show()



def plot_naive_bayes():

    plt.figure(figsize=(8, 5))


    for metric in metrics:
        plt.plot(nb["features"], nb[metric], marker="o", label=metric.capitalize())

    plt.xlabel("Number of Features")
    plt.ylabel("Mean Cross-Validation Score")
    plt.title("Naive Bayes Performance Across Feature Counts")

    plt.xticks([5, 10, 15, 30])
    plt.ylim(0.85, 1)
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.savefig("plots/nb_performance.png", bbox_inches="tight")
    plt.show()


def plot_noise():

    noise_df = pd.read_csv("experiments/noise_results.csv")

    plt.figure(figsize=(8, 5))

    for model_name in ["KNN", "Naive Bayes", "Decision Tree"]:

        model_data = noise_df[noise_df["model"] == model_name]

        plt.plot(model_data["noise_level"], model_data["recall"], marker="o", label=model_name)


    plt.xlabel("Noise Level")
    plt.ylabel("Mean Malignant Recall")
    plt.title("Noise Robustness Comparison")

    plt.xticks([0.0, 0.05, 0.10, 0.20])
    plt.ylim(0.85, 1)
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.savefig("plots/noise_performance.png")
    plt.show()



if __name__ == "__main__":

    plot_model_comparison()
    plot_knn()
    plot_decision_tree()
    plot_naive_bayes()
    plot_noise()