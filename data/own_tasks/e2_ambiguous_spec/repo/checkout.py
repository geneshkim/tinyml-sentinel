"""Checkout totals for the shop."""
from dataclasses import dataclass


@dataclass
class Customer:
    name: str
    is_member: bool = False   # legacy flag from the old loyalty program
    tier: str = "free"        # "free", "silver" or "gold" (new paid plans)


TAX_RATE = 0.0625


def total(customer, subtotal):
    """Order total in dollars, including sales tax."""
    return round(subtotal * (1 + TAX_RATE), 2)
