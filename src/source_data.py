from __future__ import annotations

import hashlib
import json
import math
from html import escape
from pathlib import Path
from typing import Any

import pandas as pd


def build_products() -> pd.DataFrame:
    """Справочник из 8 товаров (аналог занятия 9.4)."""
    return pd.DataFrame(
        [
            ("P001", "Python для начинающих", "книги", 390),
            ("P002", "Атлас данных", "книги", 790),
            ("P003", "USB-хаб", "электроника", 2490),
            ("P004", "Наушники", "электроника", 4990),
            ("P005", "Настольная лампа", "дом", 1200),
            ("P006", "Термокружка", "дом", 2400),
            ("P007", "Скакалка", "спорт", 890),
            ("P008", "Коврик", "спорт", 1790),
        ],
        columns=["product_id", "name", "category", "unit_price"],
    )


def generate_orders_and_events(
    n_orders: int,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Создать заказы и события, включая намеренно плохие записи."""
    orders_rows: list[dict[str, Any]] = []
    event_rows: list[dict[str, Any]] = []
    cities = ["Москва", "Тверь", "Казань", "Пермь", "Самара", "Омск"]
    sequence, completed_in_first_41 = 1, 0
    start = pd.Timestamp("2026-09-03T18:00:00Z")

    for number in range(1, n_orders + 1):
        oid = f"O{number:09d}"
        pid = f"P{1 + (number - 1) % 8:03d}"
        city = cities[(number - 1) % (4 if number <= 41 else 6)]
        promised = start + pd.Timedelta(hours=4 * (number - 1))
        ordered = promised - pd.Timedelta(days=2)
        shift = 0

        # Часть сроков и результатов моделируется по правилам учебного занятия 9.8.
        if number <= 41:
            has_delivered = number % 4 != 0 and number != 6
            if has_delivered:
                shift = [-6, 5, 0, 10, -2][completed_in_first_41 % 5]
                completed_in_first_41 += 1
        else:
            has_delivered = number % 5 != 0
            if has_delivered:
                shift = [-5, 4, 0, 8, -2][number % 5]

        delivered = promised + pd.Timedelta(hours=shift) if has_delivered else None
        orders_rows.append(
            {
                "order_id": oid,
                "product_id": pid,
                "city": city,
                "quantity": 1 + number % 3,
                "ordered_at": ordered.isoformat(),
                "promised_at": promised.isoformat(),
            }
        )
        timeline = [
            ("created", ordered + pd.Timedelta(hours=1)),
            ("shipped", ordered + pd.Timedelta(hours=12)),
            ("delivered", delivered)
            if delivered is not None
            else ("delayed", promised + pd.Timedelta(hours=6)),
        ]
        for event_type, event_at in timeline:
            event_rows.append(
                {
                    "event_id": f"E{sequence:09d}",
                    "order_id": oid,
                    "event_type": event_type,
                    "event_at": event_at.isoformat(),
                }
            )
            sequence += 1

    # Пять ошибочных событий и четыре ошибочных заказа — специально для контроля качества.
    orders_rows += [
        dict(orders_rows[0]),
        dict(
            order_id="O_BAD_PROD",
            product_id="P999",
            city="Москва",
            quantity=1,
            ordered_at=orders_rows[0]["ordered_at"],
            promised_at=orders_rows[0]["promised_at"],
        ),
        dict(
            order_id="O_BAD_QTY",
            product_id="P001",
            city="Казань",
            quantity=0,
            ordered_at=orders_rows[0]["ordered_at"],
            promised_at=orders_rows[0]["promised_at"],
        ),
        dict(
            order_id="O_BAD_CITY",
            product_id="P002",
            city="",
            quantity=2,
            ordered_at=orders_rows[0]["ordered_at"],
            promised_at=orders_rows[0]["promised_at"],
        ),
    ]
    event_rows += [
        dict(event_rows[1]),
        dict(
            event_id=f"E{sequence:09d}",
            order_id="O_NOT_FOUND",
            event_type="created",
            event_at=event_rows[0]["event_at"],
        ),
        dict(
            event_id=f"E{sequence + 1:09d}",
            order_id=orders_rows[1]["order_id"],
            event_type="delivered",
            event_at="bad-date",
        ),
        dict(
            event_id=f"E{sequence + 2:09d}",
            order_id=orders_rows[2]["order_id"],
            event_type="shipped",
            event_at="2020-01-01T00:00:00Z",
        ),
        dict(
            event_id=f"E{sequence + 3:09d}",
            order_id=orders_rows[3]["order_id"],
            event_type="cancelled",
            event_at=event_rows[2]["event_at"],
        ),
    ]

    return pd.DataFrame(orders_rows), event_rows


def build_html_catalog(products: pd.DataFrame) -> str:
    """Локальная HTML-страница каталога — без скачивания."""
    cards = []
    for p in products.itertuples(index=False):
        cards.append(
            f'<article class="product" data-id="{escape(p.product_id)}">'
            f'<h2 class="title">{escape(p.name)}</h2>'
            f'<span class="category">{escape(p.category)}</span>'
            f'<span class="price">{p.unit_price}</span></article>'
        )
    return (
        '<!doctype html><html lang="ru"><meta charset="utf-8"><main>\n'
        + "\n".join(cards)
        + "\n</main></html>\n"
    )


def collect_local_api(
    events: list[dict[str, Any]], page_size: int
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Имитация GET /api/events?page=N с одним ответом 429."""
    received: list[dict[str, Any]] = []
    request_log: list[dict[str, Any]] = []
    total_pages = math.ceil(len(events) / page_size)

    for page in range(1, total_pages + 1):
        for attempt in range(1, 4):
            status = 429 if page == 2 and attempt == 1 else 200
            request_log.append(
                {"method": "GET", "page": page, "attempt": attempt, "status": status}
            )
            if status == 200:
                received.extend(events[(page - 1) * page_size : page * page_size])
                break
        else:
            raise RuntimeError(f"Страница {page} не получена после трёх попыток")

    assert received == events
    return received, pd.DataFrame(request_log)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path: Path, value: Any) -> None:
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, default=str)
        + "\n",
        encoding="utf-8",
    )


def save_raw_sources(
    raw_dir: Path,
    orders_source: pd.DataFrame,
    html_catalog: str,
    api_received: list[dict[str, Any]],
    api_log: pd.DataFrame,
    n_orders: int,
    page_size: int,
    verbose: bool = True,
) -> dict[str, Any]:
    """Сохранить RAW один раз и защитить его манифестом SHA-256."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_paths = {
        "orders.csv": raw_dir / "orders.csv",
        "catalog.html": raw_dir / "catalog.html",
        "api_events.jsonl": raw_dir / "api_events.jsonl",
        "api_requests.csv": raw_dir / "api_requests.csv",
    }
    manifest_path = raw_dir / "source_manifest.json"

    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["n_orders"] == n_orders and manifest["page_size"] == page_size
        for name, path in raw_paths.items():
            if not path.is_file() or sha256_file(path) != manifest["files"][name]:
                raise ValueError(
                    f"Защита RAW: исходный файл {name} отсутствует или был изменён"
                )
        if verbose:
            print("RAW существует: проверили хеши, исходные данные НЕ перезаписаны.")
        return manifest

    if any(path.exists() for path in raw_paths.values()):
        raise FileExistsError(
            "Есть RAW без manifest: не перезаписываем сомнительные источники"
        )

    orders_source.to_csv(raw_paths["orders.csv"], index=False, encoding="utf-8")
    raw_paths["catalog.html"].write_text(html_catalog, encoding="utf-8")
    raw_paths["api_events.jsonl"].write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            for row in api_received
        ),
        encoding="utf-8",
    )
    api_log.to_csv(raw_paths["api_requests.csv"], index=False, encoding="utf-8")

    manifest = {
        "n_orders": n_orders,
        "page_size": page_size,
        "provenance": "Данные полностью сформированы внутри пайплайна; сценарий синтетический",
        "files": {name: sha256_file(path) for name, path in raw_paths.items()},
    }
    write_json(manifest_path, manifest)
    if verbose:
        print("RAW сохранён:", ", ".join(raw_paths))
    return manifest


def read_raw_sources(
    raw_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Прочитать три формата с диска как новые источники."""
    from bs4 import BeautifulSoup

    raw_orders = pd.read_csv(
        raw_dir / "orders.csv",
        dtype={"order_id": "string", "product_id": "string", "city": "string"},
    )

    soup = BeautifulSoup((raw_dir / "catalog.html").read_text(encoding="utf-8"), "html.parser")
    parsed_products = []
    for card in soup.select("article.product"):
        parsed_products.append(
            {
                "product_id": card.get("data-id"),
                "name": card.select_one(".title").get_text(strip=True),
                "category": card.select_one(".category").get_text(strip=True),
                "unit_price": int(card.select_one(".price").get_text(strip=True)),
            }
        )
    raw_products = pd.DataFrame(parsed_products)

    with (raw_dir / "api_events.jsonl").open(encoding="utf-8") as file:
        raw_events = pd.DataFrame(
            [json.loads(line) for line in file if line.strip()]
        )

    return raw_orders, raw_products, raw_events