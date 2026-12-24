---
id: sql-for-ml
title: SQL for ML Engineers
summary: Selecting, joining, aggregating and window functions, plus how to build features without leaking the future.
minutes: 20
xp: 70
tags: sql, data, features
---

Most of the world's training data lives in databases and warehouses, and the fastest way to slice it is still SQL. ML engineers write SQL to explore data, build training sets and compute features, and nearly every data-science interview includes a SQL round.

## The core

```sql
SELECT user_id, COUNT(*) AS n_orders, SUM(amount) AS total
FROM orders
WHERE status = 'paid'
GROUP BY user_id
HAVING COUNT(*) >= 3
ORDER BY total DESC
LIMIT 10;
```

The logical order of evaluation is worth memorising, because it explains most "why doesn't this work?" moments: `FROM` → `WHERE` → `GROUP BY` → `HAVING` → `SELECT` → `ORDER BY` → `LIMIT`. `WHERE` filters rows before grouping; `HAVING` filters groups after it.

## Joins

```sql
SELECT u.user_id, u.country, o.amount
FROM users AS u
LEFT JOIN orders AS o ON o.user_id = u.user_id;
```

An `INNER JOIN` keeps only matched rows; a `LEFT JOIN` keeps every row from the left table and fills missing matches with `NULL`. Use the left join when you're building one training row per user and some users have no orders. Those users still need a row, with zero orders as a feature.

## Window functions

Window functions compute across related rows *without* collapsing them, and they're perfect for sequential features:

```sql
SELECT user_id, order_time, amount,
       ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY order_time) AS order_number,
       LAG(order_time) OVER (PARTITION BY user_id ORDER BY order_time) AS previous_order,
       AVG(amount) OVER (PARTITION BY user_id ORDER BY order_time
                         ROWS BETWEEN 3 PRECEDING AND 1 PRECEDING) AS avg_last_3
FROM orders;
```

Note the `1 PRECEDING` at the end of the frame: the running average excludes the current order, so it only uses information available *before* it.

## Point-in-time correctness

The most expensive SQL bug in machine learning is **using the future to predict the past**. If you predict whether a user churns on 1 March, every feature must be computed from data available before 1 March. A feature like "total orders" computed over the whole table includes orders placed *after* the prediction date, so the model trains on information it won't have in production. It looks brilliant offline and fails live.

The fix is to anchor every feature to a cutoff time: `WHERE event_time < :cutoff`, or a join on `event_time < label_time` when each example has its own timestamp.

:::callout interview Interview insight
SQL interviews love "second highest salary", "top-N per group" (use `ROW_NUMBER()` over a partition, then filter) and "day-over-day change" (use `LAG`). Say how you'd handle ties and `NULL`s before you write the query.
:::

:::exercise
id: sql-pit-features
title: Point-in-time features with SQLite
--- prompt
Write `user_features(conn, cutoff)` that returns a list of `(user_id, n_orders, total_amount)` tuples, **one per user in the `users` table**, sorted by `user_id`, counting only orders with `order_date < cutoff` (dates are ISO strings like `'2026-03-01'`, so string comparison works). Users with no qualifying orders get `0` and `0.0`. The database has tables `users(user_id)` and `orders(user_id, order_date, amount)`.
--- starter
import sqlite3

def user_features(conn, cutoff):
    return []
--- solution
import sqlite3

def user_features(conn, cutoff):
    rows = conn.execute(
        """
        SELECT u.user_id,
               COUNT(o.user_id) AS n_orders,
               COALESCE(SUM(o.amount), 0.0) AS total
        FROM users AS u
        LEFT JOIN orders AS o
          ON o.user_id = u.user_id AND o.order_date < ?
        GROUP BY u.user_id
        ORDER BY u.user_id
        """,
        (cutoff,),
    ).fetchall()
    return [(uid, int(n), float(t)) for uid, n, t in rows]
--- tests
import sqlite3
conn = sqlite3.connect(":memory:")
conn.executescript("""
CREATE TABLE users(user_id INTEGER);
CREATE TABLE orders(user_id INTEGER, order_date TEXT, amount REAL);
INSERT INTO users VALUES (1), (2), (3);
INSERT INTO orders VALUES
  (1, '2026-01-05', 20.0), (1, '2026-02-10', 30.0), (1, '2026-03-15', 99.0),
  (2, '2026-03-02', 50.0),
  (3, '2026-02-28', 5.5);
""")
out = user_features(conn, "2026-03-01")
assert out == [(1, 2, 50.0), (2, 0, 0.0), (3, 1, 5.5)], f"Expected [(1, 2, 50.0), (2, 0, 0.0), (3, 1, 5.5)], got {out}"
assert user_features(conn, "2027-01-01")[0] == (1, 3, 149.0), "With a later cutoff, user 1 has all three orders"
--- hint
Put the date condition inside the `LEFT JOIN ... ON` clause, not in `WHERE`, or users without early orders disappear. `COUNT(o.user_id)` counts only matched rows; `COALESCE(SUM(...), 0.0)` turns NULL into 0.
:::

:::quiz
Q: Which clause filters groups after aggregation?
- WHERE
+ HAVING
- ORDER BY
E: WHERE filters rows before GROUP BY; HAVING filters the aggregated groups.

Q: You build one training row per user with a LEFT JOIN to orders, but put `WHERE o.order_date < '2026-03-01'` in the WHERE clause. What goes wrong?
+ Users with no early orders are dropped
- The query becomes slower, but its result is correct
- SQLite raises an error, since dates aren't numbers
E: Their joined rows are NULL, and the WHERE clause removes them. A WHERE condition on the right table turns a LEFT JOIN into an inner join in effect. Put the condition in the ON clause.

Q: You're predicting churn as of 1 March. Which feature is leaky?
- Number of logins in February, counted on the day after the month ended
+ All support tickets ever filed, including March's
- Days since sign-up as of 1 March
E: Any feature that includes events after the prediction time uses information the model won't have in production.

Q: Which window function gives the previous row's value within each partition?
+ LAG
- LEAD
- RANK
E: LAG looks back; LEAD looks forward.
:::
