from sklearn.ensemble import RandomForestClassifier

NAME = "random_forest"
CONFIG = {
    "n_estimators": 300,
    "max_depth": None,
    "max_features": "sqrt",
    "min_samples_leaf": 1,
    "class_weight": None,
    "bootstrap": True,
}


def build(seed: int, jobs: int) -> RandomForestClassifier:
    return RandomForestClassifier(random_state=seed, n_jobs=jobs, **CONFIG)
