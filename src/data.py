import io
import os
from urllib.parse import urlparse

import numpy as np
import pandas as pd

from src.config import ALL_FEATURES, TARGET


def parse_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.strip("/"):
        raise ValueError(f"Некорректный S3 URI: {uri!r}")
    return parsed.netloc, parsed.path.lstrip("/")


def get_s3_client():
    import boto3  # импорт внутри функции: тестам boto3 не нужен

    return boto3.client("s3", endpoint_url=os.getenv("S3_ENDPOINT_URL"))


def load_csv_from_s3(bucket: str, key: str, client=None) -> pd.DataFrame:
    client = client or get_s3_client()
    obj = client.get_object(Bucket=bucket, Key=key)
    return pd.read_csv(io.BytesIO(obj["Body"].read()))


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    df = df.dropna(subset=[TARGET])
    df = df[df[TARGET] > 0]
    return df[ALL_FEATURES].copy(), df[TARGET].astype(float)


_BOROUGHS = [
    "Kensington and Chelsea", "Westminster", "Camden", "Hackney",
    "Haringey", "Newham", "Kingston upon Thames", "Croydon",
]  # fmt: skip
_BOROUGH_PRICE_FACTOR = np.array([1.5, 1.45, 1.25, 1.0, 0.9, 0.8, 0.85, 0.7])
_BOROUGH_P = np.array([0.08, 0.14, 0.12, 0.14, 0.12, 0.14, 0.12, 0.14])
_BOROUGH_P_DRIFT = np.array([0.20, 0.25, 0.18, 0.10, 0.06, 0.06, 0.05, 0.10])


def generate_demo_data(
    n: int = 500, seed: int = 42, drift: float = 0.0, missing_frac: float = 0.0
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    p = (1 - drift) * _BOROUGH_P + drift * _BOROUGH_P_DRIFT
    borough_idx = rng.choice(len(_BOROUGHS), n, p=p)
    borough = np.array(_BOROUGHS)[borough_idx]

    room = rng.choice(["Entire home/apt", "Private room", "Shared room"], n, p=[0.62, 0.35, 0.03])
    prop = np.empty(n, dtype=object)
    for rt, options, probs in [
        ("Entire home/apt", ["Entire rental unit", "Entire home", "Entire condo"], [0.55, 0.3, 0.15]),
        ("Private room", ["Private room in rental unit", "Private room in home"], [0.6, 0.4]),
        ("Shared room", ["Shared room in rental unit"], [1.0]),
    ]:
        mask = room == rt
        prop[mask] = rng.choice(options, int(mask.sum()), p=probs)

    accommodates = np.clip(rng.poisson(2.5 + 1.5 * drift, n) + 1, 1, 16)
    bedrooms = np.clip(np.round(accommodates / 2.2 + rng.normal(0, 0.5, n)), 0, 8)
    beds = np.clip(np.round(accommodates / 1.8 + rng.normal(0, 0.5, n)), 1, 12)
    bathrooms = rng.choice([1.0, 1.5, 2.0, 2.5], n, p=[0.6, 0.15, 0.2, 0.05])
    minimum_nights = rng.choice([1, 2, 3, 4, 7, 30], n, p=[0.3, 0.3, 0.15, 0.1, 0.05, 0.1]).astype(float)

    room_factor = pd.Series(room).map(
        {"Entire home/apt": 1.0, "Private room": 0.45, "Shared room": 0.25}
    ).to_numpy()
    price = (
        (35 + 22 * accommodates + 18 * bedrooms)
        * room_factor
        * _BOROUGH_PRICE_FACTOR[borough_idx]
        * np.exp(rng.normal(0, 0.3, n))
    ).round(2)

    df = pd.DataFrame(
        {
            "listing_id": 1_000_000 + np.arange(n),
            "snapshot_date": "2026-09-17",
            "latitude": (51.5 + rng.normal(0, 0.07, n)).round(6),
            "longitude": (-0.12 + rng.normal(0, 0.1, n)).round(6),
            "accommodates": accommodates,
            "bathrooms": bathrooms,
            "bedrooms": bedrooms,
            "beds": beds,
            "minimum_nights": minimum_nights,
            "neighbourhood_cleansed": borough,
            "property_type": prop,
            "room_type": room,
            "price": price,
        }
    )
    if missing_frac > 0:
        for col in ["bedrooms", "bathrooms", "property_type"]:
            df.loc[rng.random(n) < missing_frac, col] = np.nan
    return df
