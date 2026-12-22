from sklearn.naive_bayes import MultinomialNB

NAME = "naive_bayes"
CONFIG = {"variant": "MultinomialNB", "alpha": 0.1, "fit_prior": True}


def build(seed: int, jobs: int) -> MultinomialNB:
    del seed, jobs
    return MultinomialNB(alpha=CONFIG["alpha"], fit_prior=CONFIG["fit_prior"])
