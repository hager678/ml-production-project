"""Wrapper feature selection with Recursive Feature Elimination (RFE)."""

import pandas as pd
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from production_app.logging_config import get_logger

logger = get_logger(__name__)

# Chosen with 5-fold cross-validation on the training set only.
N_FEATURES = 15


def select_features(
    x_train: pd.DataFrame, y_train: pd.Series, random_state: int
) -> list[str]:
    """Return the selected names in dataset order, using training data only."""
    scaled = StandardScaler().fit_transform(x_train)
    selector = RFE(
        LogisticRegression(max_iter=1000, random_state=random_state),
        n_features_to_select=N_FEATURES,
    )
    selector.fit(scaled, y_train)
    selected = x_train.columns[selector.support_].tolist()
    logger.info("Selected %d of %d features", len(selected), x_train.shape[1])
    return selected
