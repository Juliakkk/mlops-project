import numpy as np
import pandas as pd

from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from src.data import generate_demo_data, split_features_target
from src.pipeline import build_pipeline, evaluate


def test_number_of_predictions_matches_input(fitted_pipeline, split_data):
    _, X_test, _, _ = split_data
    predictions = fitted_pipeline.predict(X_test)
    assert len(predictions) == len(X_test)
    assert np.isfinite(predictions).all()
    assert (predictions > 0).all()


def test_preprocessing_output_shape(fitted_pipeline, split_data):
    X_train, X_test, _, _ = split_data
    transformed = fitted_pipeline.named_steps["preprocess"].transform(X_test)
    n_onehot = sum(X_train[c].nunique() for c in CATEGORICAL_FEATURES)
    assert transformed.shape == (len(X_test), len(NUMERIC_FEATURES) + n_onehot)


def test_scaler_is_fitted_on_train_only(fitted_pipeline, split_data):
    X_train, X_test, _, _ = split_data
    scaler = (
        fitted_pipeline.named_steps["preprocess"]
        .named_transformers_["num"]
        .named_steps["scaler"]
    )
    assert np.allclose(scaler.mean_, X_train[NUMERIC_FEATURES].mean().to_numpy())
    assert not np.allclose(scaler.mean_, X_test[NUMERIC_FEATURES].mean().to_numpy())


def test_pipeline_handles_missing_values_and_unknown_category(fitted_pipeline):
    row = pd.DataFrame(
        [
            {
                "latitude": 51.5, "longitude": -0.12, "accommodates": 2.0,
                "bathrooms": np.nan, "bedrooms": np.nan, "beds": 1.0,
                "minimum_nights": 2.0, "neighbourhood_cleansed": "Atlantis",
                "property_type": "Treehouse", "room_type": "Entire home/apt",
            }
        ]
    )  # fmt: skip
    assert len(fitted_pipeline.predict(row)) == 1


def test_pipeline_trains_on_data_with_missing_values():
    df = generate_demo_data(n=200, seed=1, missing_frac=0.1)
    X, y = split_features_target(df)
    pipeline = build_pipeline(n_estimators=5, max_depth=3).fit(X, y)
    assert len(pipeline.predict(X)) == len(X)


def test_evaluate_returns_regression_metrics(fitted_pipeline, split_data):
    _, X_test, _, y_test = split_data
    metrics = evaluate(fitted_pipeline, X_test, y_test)
    assert set(metrics) == {"mae", "rmse", "r2"}
    assert metrics["rmse"] >= metrics["mae"] >= 0
