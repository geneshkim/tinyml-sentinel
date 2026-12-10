"""Order API: turns order records into JSON-ready dicts."""
from datetime import date


def format_date(d: date) -> str:
    return d.strftime("%m/%d/%Y")


def order_to_json(order):
    return {"id": order["id"], "placed": format_date(order["placed"]), "total": order["total"]}
