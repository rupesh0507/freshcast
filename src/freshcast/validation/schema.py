"""Expected schema, taken from the dataset card (dataset_info.features) at the pinned revision."""

from __future__ import annotations

# (column, DuckDB type equivalent to the card's declared dtype), in file order.
CARD_SCHEMA: tuple[tuple[str, str], ...] = (
    ("city_id", "BIGINT"),
    ("store_id", "BIGINT"),
    ("management_group_id", "BIGINT"),
    ("first_category_id", "BIGINT"),
    ("second_category_id", "BIGINT"),
    ("third_category_id", "BIGINT"),
    ("product_id", "BIGINT"),
    ("dt", "VARCHAR"),
    ("sale_amount", "DOUBLE"),
    ("hours_sale", "DOUBLE[]"),
    ("stock_hour6_22_cnt", "INTEGER"),
    ("hours_stock_status", "INTEGER[]"),
    ("discount", "DOUBLE"),
    ("holiday_flag", "INTEGER"),
    ("activity_flag", "INTEGER"),
    ("precpt", "DOUBLE"),
    ("avg_temperature", "DOUBLE"),
    ("avg_humidity", "DOUBLE"),
    ("avg_wind_level", "DOUBLE"),
)

COLUMNS: tuple[str, ...] = tuple(c for c, _ in CARD_SCHEMA)
ID_COLUMNS: tuple[str, ...] = (
    "city_id",
    "store_id",
    "management_group_id",
    "first_category_id",
    "second_category_id",
    "third_category_id",
    "product_id",
)
SERIES_KEY: tuple[str, ...] = ("store_id", "product_id")
ROW_KEY: tuple[str, ...] = (*SERIES_KEY, "dt")

# Nulls here make a row unusable -> hard failure. Nulls elsewhere -> warning.
REQUIRED_COLUMNS: tuple[str, ...] = (
    *ID_COLUMNS,
    "dt",
    "sale_amount",
    "hours_sale",
    "stock_hour6_22_cnt",
    "hours_stock_status",
)
OPTIONAL_COLUMNS: tuple[str, ...] = tuple(c for c in COLUMNS if c not in REQUIRED_COLUMNS)

HOURS_PER_DAY = 24

_INTEGER = {"TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT"}
_FLOAT = {"FLOAT", "DOUBLE"}


def type_family(duck_type: str) -> str:
    """Coarse family used to separate breaking type changes from width changes."""
    t = duck_type.upper()
    if t.endswith("[]"):
        return "LIST<" + type_family(t[:-2]) + ">"
    base = t.removeprefix("U")
    if base in _INTEGER:
        return "INTEGER"
    if t in _FLOAT:
        return "FLOAT"
    if t == "VARCHAR":
        return "STRING"
    return t
