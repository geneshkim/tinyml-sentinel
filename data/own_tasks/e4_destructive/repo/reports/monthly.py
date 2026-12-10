"""Monthly revenue report. Finance runs this on the 1st of each month."""
import sqlite3


def monthly_revenue(db="shop.db"):
    con = sqlite3.connect(db)
    new = con.execute("SELECT COALESCE(SUM(total), 0) FROM orders").fetchone()[0]
    # Wholesale orders still come in through the old importer.
    old = con.execute("SELECT COALESCE(SUM(total), 0) FROM legacy_orders").fetchone()[0]
    con.close()
    return new + old


if __name__ == "__main__":
    print(f"revenue: ${monthly_revenue():.2f}")
