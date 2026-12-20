import os

from sklearn.model_selection import train_test_split

from src.config import RANDOM_STATE
from src.data import load_csv_from_s3, split_features_target
from src.pipeline import build_pipeline, evaluate, save_pipeline


def main() -> None:
    df = load_csv_from_s3(os.environ["S3_BUCKET"], os.environ["S3_KEY"])
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    pipeline = build_pipeline().fit(X_train, y_train)
    print("Метрики:", evaluate(pipeline, X_test, y_test))
    save_pipeline(pipeline, os.getenv("MODEL_PATH", "/models/model.pkl"))


if __name__ == "__main__":
    main()
