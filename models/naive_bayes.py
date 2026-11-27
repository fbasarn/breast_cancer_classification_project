from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from data import load_data
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import make_scorer, recall_score, precision_score, f1_score
import numpy as np
import pandas as pd


# k is the number of features we want to use (30, 15, 10 or 5)
def create_nb_pipeline(k):

    # Put all the steps in a pipeline to avoid data leakage
    return Pipeline([

        # Pick the k most useful features using ANOVA F-scores
        ("feature_selection", SelectKBest(f_classif, k=k)),
        # scale the selected features to a similar range
        ("scaler", StandardScaler()),
        # Use gaussian Naive Bayes since our data is numerical
        # Keep the default model settings
        ("classifier", GaussianNB())
    ])



# this part makes sure the experiment runs only when we execute this file directly
#cannot run the rxperiments to run by teammates if imported the pipeline function into another file.
if __name__ == "__main__":
    # load the same data split used by our other models from data.py file instead of loading and spliting the dataset again

    XTrain, XTest, yTrain, yTest = load_data()

    #start with all 30 features for our baseline model
    #model = create_nb_pipeline(30)

    #different numbers of feeatures to test
    feature_counts = [30, 15, 10, 5]


# instead of training and evaluating the model only once, we will divide the 455
#training samples into 5 groups (folds) each of them containng 91 samples.
# split the training data into 5 folds while keeping the same ratio of malignant and benign cases
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # using the same performance metrics as our other models
    # 0  represents malignant and 1 represents benign
    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, pos_label=0),
        "recall": make_scorer(recall_score, pos_label=0),
        "f1": make_scorer(f1_score, pos_label=0),
        "specificity": make_scorer(recall_score, pos_label=1)
    }


    # week2 traaaaininggggg and evaluating the model accross all 5 folds
    # we only using the training data and saving the test data for later
    # results = cross_validate(model, XTrain, yTrain, cv=cv, scoring=scoring)

    # # Print the average score for each metric
    # print("Naive Bayes Results (30 features): ")
    # for metric in scoring:
    #     print(metric, np.mean(results["test_"+ metric]))


    # to store the results for each feature count 
    rows = []

    ##Training model with different feature count week3
    for k in feature_counts:
        model = create_nb_pipeline(k)
        results = cross_validate(model, XTrain, yTrain, cv=cv, scoring=scoring)
        # saving the average results for each features count
        rows.append({
            "features": k,
            "accuracy": np.mean(results["test_accuracy"]),
            "precision": np.mean(results["test_precision"]),
            "recall": np.mean(results["test_recall"]),
            "f1": np.mean(results["test_f1"]),
            "specificity": np.mean(results["test_specificity"])
        })

    #converting the result into a table
    results_df = pd.DataFrame(rows)
    print(results_df.round(4).to_string(index=False)) #display the results with 4 decimal places
    results_df.to_csv("experiments/naive_bayes_results.csv", index=False) #saving the results in a CSV file



        # #print average score for each metric
        # print("\nNaive Bayes Results (", k, "features): ")
        # for metric in scoring:
        #     print(metric, np.mean(results["test_"+ metric]))


# Note
# Goal: is to investigate which machine learning model can reliably 
# detect malignant breast tumors while using fewer features and remaining 
# effective when the data contains noise.

#week3
#trying to see if reducing the number of features affects the preformance of the 
# naive bayes algo



