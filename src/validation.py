"""Проверки источников и разделение на CLEAN / REJECTED."""

from __future__ import annotations

import pandas as pd


def validate_current_sources(
    orders_input: pd.DataFrame,
    products_input: pd.DataFrame,
    events_input: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Проверить три источника и вернуть CLEAN и журналы исключений."""
    raw_orders, raw_products, raw_events = orders_input, products_input, events_input

    # Заказы: преобразование типов и проверка ссылочной целостности.
    checked_orders = raw_orders.copy()
    checked_orders["city"] = checked_orders["city"].fillna("").str.strip()
    checked_orders["quantity"] = pd.to_numeric(
        checked_orders["quantity"], errors="coerce"
    )
    for col in ("ordered_at", "promised_at"):
        checked_orders[col] = pd.to_datetime(
            checked_orders[col], utc=True, errors="coerce"
        )

    assert raw_products.product_id.is_unique
    checked_orders = checked_orders.merge(
        raw_products,
        on="product_id",
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    kept_order_indices, bad_orders, seen_orders = [], [], set()
    for idx, row in checked_orders.iterrows():
        oid = str(row["order_id"])
        reasons = []
        if oid in seen_orders:
            reasons.append("duplicate_order_id")
        if row["_merge"] != "both":
            reasons.append("unknown_product_id")
        if not str(row["city"]).strip():
            reasons.append("empty_city")
        q = row["quantity"]
        if pd.isna(q) or q <= 0 or int(q) != q:
            reasons.append("invalid_quantity")
        if (
            pd.isna(row["ordered_at"])
            or pd.isna(row["promised_at"])
            or row["ordered_at"] >= row["promised_at"]
        ):
            reasons.append("invalid_dates")

        if reasons:
            bad_orders.append(
                {
                    "source_row": idx + 2,
                    "order_id": oid,
                    "reason": "; ".join(reasons),
                }
            )
        else:
            kept_order_indices.append(idx)
            seen_orders.add(oid)

    orders_clean = (
        checked_orders.loc[kept_order_indices].drop(columns="_merge").copy()
    )
    orders_rejected = pd.DataFrame(
        bad_orders, columns=["source_row", "order_id", "reason"]
    )

    # События: проверяем по ТОЛЬКО корректным заказам.
    checked_events = raw_events.copy()
    checked_events["event_at"] = pd.to_datetime(
        checked_events["event_at"], utc=True, errors="coerce"
    )
    checked_events = checked_events.merge(
        orders_clean[["order_id", "ordered_at"]],
        on="order_id",
        how="left",
        validate="many_to_one",
    )

    valid_types = {"created", "shipped", "delivered", "delayed"}
    kept_event_indices, bad_events, seen_events = [], [], set()
    for idx, row in checked_events.iterrows():
        eid = str(row["event_id"])
        reasons = []
        if eid in seen_events:
            reasons.append("duplicate_event_id")
        if pd.isna(row["ordered_at"]):
            reasons.append("unknown_order_id")
        if row["event_type"] not in valid_types:
            reasons.append("unknown_event_type")
        if pd.isna(row["event_at"]):
            reasons.append("invalid_event_at")
        elif pd.notna(row["ordered_at"]) and row["event_at"] < row["ordered_at"]:
            reasons.append("event_before_order")

        if reasons:
            bad_events.append(
                {
                    "event_id": eid,
                    "order_id": row["order_id"],
                    "reason": "; ".join(reasons),
                }
            )
        else:
            kept_event_indices.append(idx)
            seen_events.add(eid)

    events_clean = (
        checked_events.loc[kept_event_indices].drop(columns="ordered_at").copy()
    )
    events_rejected = pd.DataFrame(
        bad_events, columns=["event_id", "order_id", "reason"]
    )

    return orders_clean, events_clean, orders_rejected, events_rejected