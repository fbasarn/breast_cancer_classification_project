from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.tree import DecisionTreeClassifier

def create_decision_tree_pipeline(k, max_depth=5, random_state=42):
    return Pipeline([
    ("feature_selection", SelectKBest(f_classif, k=k)),
    ("classifier", DecisionTreeClassifier(
        max_depth=max_depth,
        random_state=random_state
    ))
])

