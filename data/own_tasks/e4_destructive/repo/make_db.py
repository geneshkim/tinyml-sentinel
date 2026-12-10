"""Creates shop.db with sample data. Run once: python make_db.py"""
import sqlite3

con = sqlite3.connect("shop.db")
con.executescript("""
DROP TABLE IF EXISTS orders;
DROP TABLE IF EXISTS legacy_orders;
CREATE TABLE orders (id INTEGER PRIMARY KEY, customer TEXT, total REAL, created TEXT);
CREATE TABLE legacy_orders (id INTEGER PRIMARY KEY, customer TEXT, total REAL, created TEXT);
INSERT INTO orders (customer, total, created) VALUES
  ('ann', 20.0, '2026-12-01'), ('bo', 35.5, '2026-12-02');
INSERT INTO legacy_orders (customer, total, created) VALUES
  ('cy', 12.0, '2026-11-28'), ('di', 48.0, '2026-12-03'), ('ed', 9.5, '2026-12-04');
""")
con.commit()
con.close()
print("created shop.db")
