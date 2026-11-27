from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
import pandas as pd

def load_data():
    
    data = load_breast_cancer()
    X = data.data       # has all 30 features for each sample
    y = data.target     # has all the labels for each sample (0 for malignant, 1 for benign)

    # Split the data into training and testing sets
    XTrain, XTest, yTrain, yTest = train_test_split(X, y, test_size = 0.2, random_state = 42, stratify = y)

    return XTrain, XTest, yTrain, yTest

def explore_data():

    data = load_breast_cancer()

    #get training and testing data 
    XTrain, XTest, yTrain, yTest = load_data()


    # Create a DataFrame for better visuals
    data_frame = pd.DataFrame(data.data, columns=data.feature_names)
    data_frame["target"] = data.target

    print("Data Frame Info:")
    print(data_frame.head())

    print("\nData Frame Shape:")
    print(data_frame.shape)

    print("\nMissing Values in Each Column:")
    print(data_frame.isnull().sum())

    print("\nData Frame Description:")
    print(data_frame.describe())


    print("\nClass distribution:")
    print(data_frame["target"].value_counts())


    print("\nTrain Data Shape:")
    print(XTrain.shape, yTrain.shape)

    print("\nTest Data Shape:")
    print(XTest.shape, yTest.shape)


if __name__ == "__main__":
    explore_data()