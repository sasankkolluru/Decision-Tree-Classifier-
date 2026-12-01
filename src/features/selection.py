from sklearn.feature_selection import SelectKBest, chi2


def make_chi2_selector(k: int = 12) -> SelectKBest:
    """Create Chi-Square selector. Features must be non-negative."""
    if k < 1:
        raise ValueError("Chi-Square feature count must be at least 1.")
    return SelectKBest(score_func=chi2, k=k)
