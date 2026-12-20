import io
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.config import ALL_FEATURES, TARGET
from src.data import load_csv_from_s3, parse_s3_uri, split_features_target


def test_parse_s3_uri():
    assert parse_s3_uri("s3://my-bucket/folder/data.csv") == ("my-bucket", "folder/data.csv")


@pytest.mark.parametrize("bad", ["http://x/y.csv", "s3://bucket", "data.csv"])
def test_parse_s3_uri_rejects_bad_uri(bad):
    with pytest.raises(ValueError):
        parse_s3_uri(bad)


def test_load_csv_from_s3_uses_mock_client(demo_df):
    client = MagicMock()
    client.get_object.return_value = {
        "Body": io.BytesIO(demo_df.to_csv(index=False).encode("utf-8"))
    }

    result = load_csv_from_s3("bucket", "data.csv", client=client)

    client.get_object.assert_called_once_with(Bucket="bucket", Key="data.csv")
    assert result.shape == demo_df.shape
    assert list(result.columns) == list(demo_df.columns)


def test_split_features_target_drops_service_columns(demo_df):
    X, y = split_features_target(demo_df)
    assert list(X.columns) == ALL_FEATURES
    for col in (TARGET, "listing_id", "snapshot_date"):
        assert col not in X.columns
    assert len(X) == len(y) == len(demo_df)


def test_split_features_target_drops_bad_prices(demo_df):
    df = demo_df.copy()
    df.loc[0:2, TARGET] = np.nan
    df.loc[3:5, TARGET] = 0
    df.loc[6, TARGET] = -10
    X, y = split_features_target(df)
    assert len(X) == len(y) == len(df) - 7
    assert (y > 0).all()
