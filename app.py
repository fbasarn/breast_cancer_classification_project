import numpy as np
import streamlit as st
import os
from data import load_data
from models.decision_tree import create_decision_tree_pipeline
from models.knn import create_pipeline
from models.naive_bayes import create_nb_pipeline

# Title of the page and loading the data, load data does the 80/20 data split
st.title("Breast Tumor Classifier")
st.caption("Class project demo. Not a medical tool.")

XTrain, XTest, yTrain, yTest = load_data()


# False = demo uses training samples (safe while we're still developing).
# Set to True only after the final settings are chosen (Dec 7-11).
USE_TEST_DATA = False

if USE_TEST_DATA:
    X_demo, y_demo = XTest, yTest
else:
    X_demo, y_demo = XTrain, yTrain
    st.caption("Showing training samples (the model has already seen these).")

# This is what choices will show on the sidebar.
# We can see the model name, number of features (30, 15, 10, 5),
# and the noise level. User will be able to pick from these choices
# and the results will be filtered
model_name = st.sidebar.selectbox("Model", ["Decision Tree", "KNN", "Naive Bayes"])
k = st.sidebar.selectbox("Number of features", [30, 15, 10, 5])
noise_levels = [0.0, 0.05, 0.10, 0.20]
noise = st.sidebar.select_slider("Noise level", options=noise_levels, value=0.0)
idx = int(st.sidebar.number_input("Sample number", 0, len(X_demo) - 1, 0, step=1))


# Here we build and train the model using the create pipeline functions in each model
# in model.fit we send the training data only,
# for now the settings are placeholder settings, to be replaced with the best configs, like max_depth=5 and 9 neighbours for knn
# We need to change it to whichever our results show the best
if model_name == "Decision Tree":
    model = create_decision_tree_pipeline(k, max_depth=5)
elif model_name == "KNN":
    model = create_pipeline(k, 9)
else:
    model = create_nb_pipeline(k)

model.fit(XTrain, yTrain)


# Here we just pick one tumor and add noise. Below code grabs one row
# It's written as a slice, not XTest[idx], because the model expects a table of rows, even if there's only one.
x = X_demo[idx:idx + 1]

# If the noise is more than 0, we just add random numbers to the measurements.
# The size of the noise is noise times each feature's spread (XTrain.std), 
# the same method as in noise.py. The default_rng(idx) makes the random numbers
#  the same every time for the same tumor, so the page doesn't change when you 
# touch an unrelated slider.
if noise > 0:
    rng = np.random.default_rng(idx)
    x = x + rng.normal(0, noise * XTrain.std(axis=0), size=x.shape)

# ---------- Step 5: predict and show the result ----------
labels = {0: "Malignant", 1: "Benign"}

prediction = model.predict(x)[0]
actual = y_demo[idx]
probability = model.predict_proba(x)[0]

st.write("Prediction:", labels[prediction])
st.write("Actual diagnosis:", labels[actual])
st.write(f"Confidence it is malignant: {probability[0]:.0%}")

if prediction == actual:
    st.success("Correct!")
elif actual == 0:
    st.error("Missed a malignant tumor (the costly mistake)")
else:
    st.warning("Benign tumor flagged as malignant")


# show plotted graph results
st.divider()
st.header("Experiment results")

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
