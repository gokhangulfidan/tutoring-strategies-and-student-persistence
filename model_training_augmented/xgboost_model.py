from xgboost import XGBClassifier

NAME = "xgboost"
CONFIG = {
    "objective": "binary:logistic",
    "tree_method": "hist",
    "device": "cpu",
    "n_estimators": 600,
    "learning_rate": 0.05,
    "early_stopping_rounds": 30,
    "eval_metric": "logloss",
    "max_depth": 6,
    "min_child_weight": 1,
    "max_bin": 256,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.0,
    "reg_lambda": 1.0,
    "scale_pos_weight": 1.0,
}


def build(seed: int, jobs: int) -> XGBClassifier:
    return XGBClassifier(random_state=seed, n_jobs=jobs, verbosity=0, **CONFIG)
