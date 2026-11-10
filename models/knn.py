from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.neighbors import KNeighborsClassifier

def create_pipeline(k, neighbors):
    return Pipeline([
        ("feature_selection", SelectKBest(f_classif, k=k)),
        ("scaler", StandardScaler()),
        ("classifier", KNeighborsClassifier(n_neighbors=neighbors))
    ])
