"""Оркестрация полного конвейера и сохранение отчётов."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .labels_ml import calculate_delivery_labels, prepare_ml_data
from .source_data import (
    build_html_catalog,
    build_products,
    collect_local_api,
    generate_orders_and_events,
    read_raw_sources,
    save_raw_sources,
    sha256_file,
    write_json,
)
from .validation import validate_current_sources


def run_pipeline(
    n_orders: int = 160,
    page_size: int = 10,
    base_dir: str | Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    if not (40 <= n_orders <= 3000):
        raise ValueError("n_orders must be between 40 and 3000")
    if page_size <= 0:
        raise ValueError("page_size must be positive")

    base_path = Path(base_dir) if base_dir is not None else Path.cwd()
    out = base_path / "block09_lesson12_standalone_output" / f"N{n_orders}_P{page_size}"
    raw_dir = out / "data" / "raw"
    clean_dir = out / "data" / "processed"
    rejected_dir = out / "data" / "rejected"
    reports_dir = out / "reports"

    for folder in (raw_dir, clean_dir, rejected_dir, reports_dir):
        folder.mkdir(parents=True, exist_ok=True)

    if verbose:
        print("Output folder:", out)

    # Шаг 2: источники в памяти.
    products = build_products()
    orders_source, event_rows = generate_orders_and_events(n_orders)
    html_catalog = build_html_catalog(products)
    api_received, api_log = collect_local_api(event_rows, page_size)

    # Шаг 3: RAW + manifest.
    manifest = save_raw_sources(
        raw_dir,
        orders_source,
        html_catalog,
        api_received,
        api_log,
        n_orders,
        page_size,
        verbose=verbose,
    )

    # Шаг 4: читаем RAW как новые источники.
    raw_orders, raw_products, raw_events = read_raw_sources(raw_dir)
    if verbose:
        print("RAW shapes:", raw_orders.shape, raw_products.shape, raw_events.shape)

    # Шаг 5: валидация.
    orders_clean, events_clean, orders_rejected, events_rejected = (
        validate_current_sources(raw_orders, raw_products, raw_events)
    )
    if verbose:
        print("CLEAN orders:", len(orders_clean), "| rejected:", len(orders_rejected))
        print("CLEAN events:", len(events_clean), "| rejected:", len(events_rejected))

    # Шаг 6: метки.
    labeled_orders = calculate_delivery_labels(orders_clean, events_clean)

    # Шаг 7: X/y и baseline.
    known, unknown, splits, metrics = prepare_ml_data(labeled_orders)
    if verbose:
        print(
            "Label distribution:",
            labeled_orders.late_delivery.value_counts(dropna=False).to_dict(),
        )
        print("Splits:", {k: len(v) for k, v in splits.items()})
        print("Baseline metrics:", metrics)

    # Шаг 8: сохраняем проверенные данные.
    orders_clean.to_csv(clean_dir / "orders_clean.csv", index=False, encoding="utf-8")
    events_clean.to_csv(clean_dir / "events_clean.csv", index=False, encoding="utf-8")
    labeled_orders.to_csv(
        clean_dir / "labeled_orders.csv", index=False, encoding="utf-8"
    )
    for name, frame in splits.items():
        frame.to_csv(clean_dir / f"{name}.csv", index=False, encoding="utf-8")
    unknown.to_csv(clean_dir / "unknown.csv", index=False, encoding="utf-8")
    orders_rejected.to_csv(
        rejected_dir / "orders_rejected.csv", index=False, encoding="utf-8"
    )
    events_rejected.to_csv(
        rejected_dir / "events_rejected.csv", index=False, encoding="utf-8"
    )

    quality_report = {
        "n_orders_requested": int(n_orders),
        "page_size": int(page_size),
        "raw": {
            "orders": int(len(raw_orders)),
            "products": int(len(raw_products)),
            "events": int(len(raw_events)),
        },
        "clean": {
            "orders": int(len(orders_clean)),
            "events": int(len(events_clean)),
        },
        "rejected": {
            "orders": int(len(orders_rejected)),
            "events": int(len(events_rejected)),
        },
        "orders_rejected_reasons": {
            str(k): int(v)
            for k, v in orders_rejected["reason"].value_counts().items()
        },
        "events_rejected_reasons": {
            str(k): int(v)
            for k, v in events_rejected["reason"].value_counts().items()
        },
        "labels": {
            str(k): int(v)
            for k, v in labeled_orders["late_delivery"]
            .value_counts(dropna=False)
            .items()
        },
        "splits": {name: int(len(frame)) for name, frame in splits.items()},
        "baseline_metrics": metrics,
        "raw_files_sha256": {
            name: sha256_file(path)
            for name, path in {
                "orders.csv": raw_dir / "orders.csv",
                "catalog.html": raw_dir / "catalog.html",
                "api_events.jsonl": raw_dir / "api_events.jsonl",
                "api_requests.csv": raw_dir / "api_requests.csv",
            }.items()
        },
    }
    write_json(reports_dir / "quality_report.json", quality_report)

    _write_data_card(reports_dir / "data_card.md", n_orders, page_size, metrics)
    _plot_counts(
        reports_dir / "record_counts.png",
        raw_orders,
        raw_events,
        orders_clean,
        events_clean,
        orders_rejected,
        events_rejected,
        splits,
    )

    if verbose:
        print("Saved outputs to:", out)
        for path in sorted(out.rglob("*")):
            if path.is_file():
                print("  ", path.relative_to(out))

    return {
        "out_dir": out,
        "manifest": manifest,
        "products": products,
        "raw_orders": raw_orders,
        "raw_products": raw_products,
        "raw_events": raw_events,
        "orders_clean": orders_clean,
        "events_clean": events_clean,
        "orders_rejected": orders_rejected,
        "events_rejected": events_rejected,
        "labeled_orders": labeled_orders,
        "known": known,
        "unknown": unknown,
        "splits": splits,
        "metrics": metrics,
        "quality_report": quality_report,
    }


def _write_data_card(
    path: Path, n_orders: int, page_size: int, metrics: dict[str, Any]
) -> None:
    text = f"""# Data Card — Delivery Delay Prediction (synthetic)

## Origin
- Generated entirely inside the pipeline; no external download.
- Synthetic scenario inspired by lesson 9.8; not real delivery history.
- n_orders = {n_orders}, page_size = {page_size}.

## Target
- `late_delivery`: 1 if delivered after `promised_at`, 0 otherwise, NA if no confirmed `delivered` event.
- NA is preserved and never replaced with 0.

## Features (X)
Allowed at order time: product_id, category, city, quantity, unit_price, promised_days, order_weekday.

## Forbidden (leakage)
delivered_at, late_delivery, event_at, event_type, has_delivered, actual_delivery_days, delay_hours.

## Splits
Chronological by ordered_at: 60% train, 20% valid, 20% test.

## Baseline metrics
{json.dumps(metrics, ensure_ascii=False, indent=2)}

## Limitations
- Synthetic data; do not use metrics for real business decisions.
- Small sample; DummyClassifier is a control baseline only.
"""
    path.write_text(text, encoding="utf-8")


def _plot_counts(
    path: Path,
    raw_orders: pd.DataFrame,
    raw_events: pd.DataFrame,
    orders_clean: pd.DataFrame,
    events_clean: pd.DataFrame,
    orders_rejected: pd.DataFrame,
    events_rejected: pd.DataFrame,
    splits: dict[str, pd.DataFrame],
) -> None:
    counts = {
        "RAW orders": len(raw_orders),
        "CLEAN orders": len(orders_clean),
        "Rejected orders": len(orders_rejected),
        "RAW events": len(raw_events),
        "CLEAN events": len(events_clean),
        "Rejected events": len(events_rejected),
        "Train": len(splits["train"]),
        "Valid": len(splits["valid"]),
        "Test": len(splits["test"]),
    }
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(list(counts.keys()), list(counts.values()), color="steelblue")
    ax.set_title("Record counts across pipeline stages")
    ax.set_ylabel("rows")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)