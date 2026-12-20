import pytest
from sklearn.model_selection import train_test_split

from src.data import generate_demo_data, split_features_target
from src.pipeline import build_pipeline


@pytest.fixture
def demo_df():
    return generate_demo_data(n=300, seed=0)


@pytest.fixture
def split_data(demo_df):
    X, y = split_features_target(demo_df)
    return train_test_split(X, y, test_size=0.25, random_state=0)


@pytest.fixture
def fitted_pipeline(split_data):
    X_train, _, y_train, _ = split_data
    return build_pipeline(n_estimators=10, max_depth=4).fit(X_train, y_train)
