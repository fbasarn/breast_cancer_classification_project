from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.naive_bayes import GaussianNB


def create_nb_pipeline(feature_count):
    if feature_count == 30:
        selection = "passthrough"
    else:
        selection = SelectKBest(score_func=f_classif, k=feature_count)

        nb_pipeline = Pipeline([
            ("feature_selection", selection),
            ("classifier", GaussianNB())
        ])

        return nb_pipeline 