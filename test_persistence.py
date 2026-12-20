import numpy as np

from src.pipeline import load_pipeline, save_pipeline


def test_save_and_load_give_same_predictions(fitted_pipeline, split_data, tmp_path):
    _, X_test, _, _ = split_data
    path = tmp_path / "model.pkl"

    save_pipeline(fitted_pipeline, path)
    loaded = load_pipeline(path)

    assert path.exists()
    assert np.allclose(fitted_pipeline.predict(X_test), loaded.predict(X_test))
