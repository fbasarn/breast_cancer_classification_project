import streamlit as st
import os
import pandas as pd
from data import load_data
from models.decision_tree import create_decision_tree_pipeline
from models.knn import create_pipeline
from models.naive_bayes import create_nb_pipeline
import p_measures
from sklearn.metrics import confusion_matrix


st.title("Breast Tumor Classifier")
XTrain, XTest, yTrain, yTest = load_data()
X_demo, y_demo = XTest, yTest

models = {
    "Decision Tree": create_decision_tree_pipeline(30, max_depth=5),
    "KNN": create_pipeline(10, 3),
    "Naive Bayes": create_nb_pipeline(5),
}

# predict and show the result
labels = {0: "Malignant", 1: "Benign"}

test_metrics = []
results = pd.DataFrame({"Actual": [labels[v] for v in y_demo]})
results.index.name = "Sample"

for name, model in models.items():
    model.fit(XTrain, yTrain)
    predictions = model.predict(X_demo)
    results[name] = [labels[p] for p in predictions]

    # Calculate final test performance
    accuracy, precision, recall, f1, specificity, confusion = (
        p_measures.calculate_perf_measures(y_demo, predictions)
    )

    # Display confusion matrix
    cm = confusion_matrix(y_demo, predictions, labels=[0, 1])
    cm_df = pd.DataFrame(
        [[f"TP = {cm[0, 0]}", f"FN = {cm[0, 1]}"],
        [f"FP = {cm[1, 0]}", f"TN = {cm[1, 1]}"]],
        index=["Actual: Malignant", "Actual: Benign"],
        columns=["Predicted: Malignant", "Predicted: Benign"],
    )
    st.write(f"{name} Confusion Matrix")
    st.write(cm_df)

    test_metrics.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Malignant Recall": recall,
        "F1": f1,
        "Specificity": specificity
        })

 

st.subheader("Final Test Performance")
test_df = pd.DataFrame(test_metrics)

st.dataframe(test_df, hide_index=True)
test_df.to_csv("experiments/test_results.csv", index=False)

only_wrong = st.checkbox("Show only samples where at least one model was wrong")
shown = results
if only_wrong:
    any_wrong = results[list(models)].ne(results["Actual"], axis=0).any(axis=1)
    shown = results[any_wrong]


def highlight_wrong(row):
    """Colour a prediction red if it doesn't match the actual diagnosis."""
    return ["background-color: #f8d7da; color: black"
            if col != "Actual" and row[col] != row["Actual"] else ""
            for col in row.index]


st.dataframe(shown.style.apply(highlight_wrong, axis=1))

# show plotted graph results
st.divider()
st.header("Training data results")

plot_files = {
    "Model comparison": "plots/models_performance_comparison.png",
    "KNN": "plots/knn_performance.png",
    "Decision Tree": "plots/dt_performance.png",
    "Naive Bayes": "plots/nb_performance.png",
    "Noise Result": "plots/noise_performance.png"
}

choice = st.selectbox("Choose a plot", list(plot_files))
path = plot_files[choice]


if os.path.exists(path):
    st.image(path)
else:
    st.info("Plot not found. Run data_plots.py first.")
