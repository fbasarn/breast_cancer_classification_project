from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
import pandas as pd

data = load_breast_cancer()
X = data.data       # has all 30 features for each sample
y = data.target     # has all the labels for each sample (0 for malignant, 1 for benign)


# Split the data into training and testing sets
XTrain, XTest, yTrain, yTest = train_test_split(X, y, test_size = 0.2, random_state = 42, stratify = y)

# Create a DataFrame for better visuals
data_frame = pd.DataFrame(X, columns=data.feature_names)
data_frame["target"] = y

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
