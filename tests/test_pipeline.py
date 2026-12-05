import hashlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.final_data_pipeline import run_pipeline
from src.labels_ml import BANNED, FEATURES


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    base = tmp_path_factory.mktemp("pipeline")
    return run_pipeline(n_orders=40, page_size=10, base_dir=base, verbose=False)


def test_raw_counts(results):
    assert len(results["raw_orders"]) == 40 + 4
    assert len(results["raw_events"]) == 3 * 40 + 5


def test_clean_and_rejected_counts(results):
    assert len(results["orders_clean"]) == 40
    assert len(results["events_clean"]) == 3 * 40
    assert len(results["orders_rejected"]) == 4
    assert len(results["events_rejected"]) == 5
    assert len(results["raw_orders"]) == len(results["orders_clean"]) + len(
        results["orders_rejected"]
    )
    assert len(results["raw_events"]) == len(results["events_clean"]) + len(
        results["events_rejected"]
    )


def test_labels_do_not_fake_zero(results):
    labeled = results["labeled_orders"]
    assert labeled.loc[labeled.delivered_at.isna(), "late_delivery"].isna().all()
    assert set(labeled.late_delivery.dropna().unique()).issubset({0, 1})


def test_no_leakage_in_features():
    assert not (set(FEATURES) & BANNED)


def test_splits_are_chronological_and_disjoint(results):
    splits = results["splits"]
    assert splits["train"].ordered_at.max() <= splits["valid"].ordered_at.min()
    assert splits["valid"].ordered_at.max() <= splits["test"].ordered_at.min()
    assert set(splits["train"].order_id).isdisjoint(splits["valid"].order_id)
    assert set(splits["train"].order_id).isdisjoint(splits["test"].order_id)
    assert set(splits["valid"].order_id).isdisjoint(splits["test"].order_id)


def test_reproducibility(tmp_path):
    run_pipeline(n_orders=40, page_size=10, base_dir=tmp_path, verbose=False)
    processed = (
        tmp_path
        / "block09_lesson12_standalone_output"
        / "N40_P10"
        / "data"
        / "processed"
    )
    first = {p.name: _sha(p) for p in sorted(processed.glob("*.csv"))}
    assert first

    run_pipeline(n_orders=40, page_size=10, base_dir=tmp_path, verbose=False)
    second = {p.name: _sha(p) for p in sorted(processed.glob("*.csv"))}
    assert first == second