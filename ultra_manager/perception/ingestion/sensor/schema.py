"""Required sensor columns."""

REQUIRED = ("timestamp", "value")
OPTIONAL = ("unit",)


def check_row(row: dict) -> list[str]:
    return [name for name in REQUIRED if name not in row]
