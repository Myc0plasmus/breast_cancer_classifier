import pandas as pd


def get_stratified_subset(X, y, fraction, random_state):
    """Select a stratified subset of the training data."""

    if fraction >= 1.0:
        return X, y

    selected_indices = []

    for label in y.unique():
        class_indices = y.index[y == label]

        n_samples = max(1, int(round(len(class_indices) * fraction)))

        n_samples = min(n_samples, len(class_indices))

        sampled = pd.Series(class_indices).sample(
            n=n_samples, random_state=random_state
        )

        selected_indices.extend(sampled.tolist())

    return X.loc[selected_indices], y.loc[selected_indices]
