"""Метка late_delivery, признаки X и baseline-модель."""

from __future__ import annotations

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score

FEATURES = [
    "product_id",
    "category",
    "city",
    "quantity",
    "unit_price",
    "promised_days",
    "order_weekday",
]

BANNED = {
    "delivered_at",
    "late_delivery",
    "event_at",
    "event_type",
    "has_delivered",
    "actual_delivery_days",
    "delay_hours",
}

assert not (set(FEATURES) & BANNED)


def calculate_delivery_labels(
    orders_valid: pd.DataFrame, events_valid: pd.DataFrame
) -> pd.DataFrame:
    """Добавить y, не заменяя отсутствие доставки на 0."""
    actual_delivery = (
        events_valid.loc[events_valid.event_type == "delivered"]
        .sort_values(["order_id", "event_at"])
        .drop_duplicates("order_id")[["order_id", "event_at"]]
        .rename(columns={"event_at": "delivered_at"})
    )
    labeled_orders = orders_valid.merge(
        actual_delivery, on="order_id", how="left", validate="one_to_one"
    )

    labeled_orders["late_delivery"] = pd.Series(
        pd.NA, index=labeled_orders.index, dtype="Int64"
    )
    delivered_mask = labeled_orders["delivered_at"].notna()
    labeled_orders.loc[delivered_mask, "late_delivery"] = (
        (
            labeled_orders.loc[delivered_mask, "delivered_at"]
            > labeled_orders.loc[delivered_mask, "promised_at"]
        )
        .astype(int)
        .to_numpy()
    )

    labeled_orders["promised_days"] = (
        (labeled_orders.promised_at - labeled_orders.ordered_at).dt.total_seconds()
        / 86400
    )
    labeled_orders["order_weekday"] = labeled_orders.ordered_at.dt.dayofweek.astype(int)

    return labeled_orders


def prepare_ml_data(labeled_orders: pd.DataFrame):
    """Сделать временное разделение и проверить базовую модель."""
    known = (
        labeled_orders.loc[labeled_orders.late_delivery.notna()]
        .sort_values(["ordered_at", "order_id"])
        .reset_index(drop=True)
    )
    unknown = labeled_orders.loc[labeled_orders.late_delivery.isna()].copy()

    n = len(known)
    assert n >= 25, "Для учебного разбиения слишком мало размеченных данных"

    train_end, valid_end = int(n * 0.6), int(n * 0.8)
    splits = {
        "train": known.iloc[:train_end].copy(),
        "valid": known.iloc[train_end:valid_end].copy(),
        "test": known.iloc[valid_end:].copy(),
    }

    assert len(splits["train"]) and len(splits["valid"]) and len(splits["test"])
    assert splits["train"].ordered_at.max() <= splits["valid"].ordered_at.min()
    assert splits["valid"].ordered_at.max() <= splits["test"].ordered_at.min()
    for left, right in (("train", "valid"), ("train", "test"), ("valid", "test")):
        assert set(splits[left].order_id).isdisjoint(splits[right].order_id)

    # DummyClassifier не использует значения X: это контрольный базовый уровень.
    model = DummyClassifier(strategy="most_frequent")
    model.fit(
        splits["train"][FEATURES],
        splits["train"].late_delivery.astype(int),
    )

    metrics = {}
    for name in ("valid", "test"):
        predictions = model.predict(splits[name][FEATURES])
        targets = splits[name].late_delivery.astype(int)
        metrics[name] = {
            "accuracy": round(float(accuracy_score(targets, predictions)), 4),
            "f1_late_1": round(
                float(f1_score(targets, predictions, zero_division=0)), 4
            ),
        }

    return known, unknown, splits, metrics