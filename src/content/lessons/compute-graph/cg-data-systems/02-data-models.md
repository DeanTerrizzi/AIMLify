---
id: data-models
title: "Data Models: Relational, Document, Graph and Events"
summary: How data is shaped before a model ever sees it. Operational and analytical systems, warehouses, lakes and lakehouses, star schemas, the relational, document and graph models, normalisation and its trade-offs, event sourcing, and why every model, feature and index is derived data.
minutes: 25
xp: 100
tags: data-modeling, sql, warehouse, documents, graphs, event-sourcing
added: 0.5.0
---

Every dataset you train on was shaped by decisions made long before anyone thought of a model: which database the application used, how its tables were split, what was kept and what was overwritten. Those decisions decide which features are easy to build, which are impossible, and whether you can reconstruct the past at all. This lesson is about the main ways of shaping data, and what each makes easy or hard.

## Two kinds of system

Most organisations run two quite different kinds of data system.

**Operational systems** run the product. A shop's database records orders as customers place them, a bank's records each payment, an app's stores each user's settings. The access pattern is **online transaction processing (OLTP)**: many small reads and writes, each touching a few rows found by key, with answers needed in milliseconds.

**Analytical systems** answer questions about the business: revenue by region per month, the share of users who returned within a week, the features of last year's fraud cases. The access pattern is **online analytical processing (OLAP)**: fewer queries, each scanning millions or billions of rows but reading only a few columns, then aggregating them.

| | Operational (OLTP) | Analytical (OLAP) |
|---|---|---|
| Typical query | Fetch or update a few rows by key | Scan many rows and aggregate |
| Users | The application, on behalf of customers | Analysts, data scientists, training jobs |
| Data | The latest state | History, often years of it |
| Bottleneck | Latency, concurrent writes | Scan throughput |

Running analytics on the operational database would slow the product down, so data is copied into a separate **data warehouse** by an **ETL** process (extract, transform, load), or by **ELT**, which loads raw data first and transforms it inside the warehouse with SQL.

A **data lake** keeps raw files of any kind, such as logs, images, JSON and Parquet, in cheap object storage, and interprets their structure only when they are read. A **lakehouse** adds a table format (Apache Iceberg, Delta Lake or Hudi) on top of those files, which brings warehouse features to the lake: tables with schemas, transactions, and **time travel**: you can ask for last Tuesday's version of a table, say, to rebuild the exact training set behind an old model.

Machine learning sits across this divide. Training data is usually assembled on the analytical side from history, while online features must come from fast operational stores. Many cases of **training–serving skew** live in the gap between the two: the same feature, computed twice, by different code, from different copies of the data.

## Systems of record and derived data

A more useful split is between data you can't rebuild and data you can.

A **system of record** holds the authoritative version of each fact: the order as the customer placed it, the payment as the bank executed it. Everything else is **derived data**, computed from the records: caches, search indexes, materialised views, aggregates in the warehouse, features in a feature store, embeddings in a vector database, and the predictions of a model. A trained model itself is derived data, a very lossy function of its training set.

Derived data can always be thrown away and recomputed, provided the source survives and the computation is reproducible. Keeping that property is one of the most valuable things an ML platform can do: if a bug corrupts a feature, you fix the code and recompute; if you can't, the corruption lives on in every model trained since.

## Star schemas

Warehouses usually organise data as a **star schema**. At the centre is a **fact table** with one row per event, such as a sale, a click or an ad impression. It is append-only and very large, and each row holds numeric **measures** (quantity, price, dwell time) and foreign keys into **dimension tables** that describe the who, what, where and when: customers, products, stores and dates.

A typical analytical query joins the fact table to a few dimensions, filters on dimension attributes and aggregates the measures:

```sql
SELECT p.category, d.month, SUM(f.quantity * f.unit_price) AS revenue
FROM fact_sales f
JOIN dim_product p ON p.product_id = f.product_id
JOIN dim_date d    ON d.date_id    = f.date_id
WHERE d.year = 2026
GROUP BY p.category, d.month;
```

A **snowflake schema** splits the dimensions further, for example moving categories into their own table. At the other extreme, **one big table** flattens everything into a single wide table. Training tables for ML are usually of this last kind: one row per labelled example, and one column per feature.

## The relational model

The relational model stores data as tables of rows and lets you query them **declaratively**: SQL says *what* result you want, and the database's query planner decides *how* to compute it: which indexes to use, in what order to join, and whether to run in parallel. That separation is why a decades-old query can get faster when the database improves.

**Normalisation** means storing each fact once. An order row holds a `product_id` rather than the product's name and category, so renaming a category is a single update. The price of normalisation is joins at read time. **Denormalisation** copies data into the places that read it, making reads faster and writes more complicated: every copy must be updated, and a missed one leaves the data inconsistent. Neither is right in general. Operational systems lean towards normalisation, while analytical and ML systems often denormalise deliberately, because their data is written once and read many times.

## The document model

A **document database** stores self-contained records, usually JSON:

```json
{
  "user_id": 4217,
  "name": "Priya",
  "addresses": [{"city": "Leeds", "default": true}, {"city": "York"}],
  "preferences": {"newsletter": false, "theme": "dark"}
}
```

Two things make documents attractive:

- **Locality.** Everything about the user comes back in one read, with no joins. If the application always loads the whole record, this is faster and simpler.
- **Flexibility.** Documents in the same collection need not share a structure. This is **schema-on-read**: the structure is interpreted when the data is read, much like dynamic typing in a programming language. Relational databases enforce **schema-on-write**, like static typing.

Documents suit data shaped like a tree: one user, with many addresses and many preferences. They struggle when records refer to each other. Many-to-one relationships (many users live in the same city) and many-to-many relationships (users follow users) need references between documents, and without joins in the database the application has to do them, with one query per reference.

Schema-on-read doesn't remove the schema. It moves it into every piece of code that reads the data, which must handle every shape the data has ever had. For ML pipelines that read years of history, that is a common source of silent bugs: a field renamed in 2024 becomes a column of missing values in your training set.

The two models have been converging. Relational databases store and index JSON columns (PostgreSQL's `jsonb`, for instance), and document databases have added joins and schema validation. Choose by the shape of your data and your queries, not by the label.

## The graph model

When many-to-many relationships are the point of the data, a **graph** is the natural model: social networks, payment networks, road networks, and knowledge graphs. A **property graph** has nodes and edges, each with a label and a set of properties, and is queried with languages such as Cypher or GQL, which make it easy to follow paths of any length:

```text
MATCH (a:Account)-[:USED_DEVICE]->(d:Device)<-[:USED_DEVICE]-(b:Account)
WHERE a.flagged = true
RETURN b
```

This query finds every account that shared a device with a flagged account, a staple of fraud detection. The same idea in SQL needs a self-join for each hop, or a **recursive common table expression** (`WITH RECURSIVE`) for paths of unknown length, which works but is clumsier.

**Triple stores** hold the same information as (subject, predicate, object) statements and are queried with SPARQL. The knowledge-graphs lesson used this view, and the graph-learning lessons showed what models can learn from such structure.

## Event sourcing

Most databases store the **current state**: the balance of an account, the contents of a basket. Each update overwrites what was there, and the history is lost.

**Event sourcing** stores the history instead. Every change is recorded as an immutable **event** in an append-only log, such as "account opened", "£100 deposited" or "item added to basket". The current state isn't stored at all: it is derived, by replaying the events in order. Systems that use this often pair it with **CQRS** (command–query responsibility segregation): writes append events, and any number of read-optimised views are built from the log for different queries.

For machine learning, an event log is close to ideal:

- **Point-in-time correctness.** You can rebuild any feature *exactly as it was* at any past moment, by replaying events up to that moment. That is what training data needs: features as they were when the prediction would have been made, without leaking the future.
- **Recomputation.** When a feature definition changes or a bug is fixed, you replay the log to rebuild every feature.
- **Audit and reproducibility.** You can explain what the system knew when it made each decision.

The costs are real too. Replaying years of events is slow, so systems save periodic **snapshots** of the state. Event formats change over time, so old events must stay readable (the encoding lesson covers how). And some data must be deletable, for example under privacy law, which sits awkwardly with an immutable log. A common answer is to encrypt each person's events with their own key, and delete the key.

## Dataframes, matrices and arrays

Models consume none of these structures directly. They want dense numerical **arrays**. **Dataframes**, in pandas, Polars or Spark, sit between the relational world and the array world: they support relational operations such as joins and group-bys, and also array-style operations, such as applying a function to a whole column.

Turning relations into arrays is a modelling step of its own. A one-to-many relationship, such as a user's past orders, has to be aggregated into a fixed number of columns, or fed to a model that accepts sequences. Categories become one-hot columns or embeddings. A user–item relationship becomes a large sparse matrix, as in matrix factorisation. For truly large arrays, such as satellite images, climate grids and model checkpoints, there are array formats and stores (HDF5, Zarr), and many relational databases now offer a vector column type for embeddings.

## Choosing a model

| The data looks like… | A good fit |
|---|---|
| Records that reference each other, with ad-hoc queries | Relational |
| Self-contained trees, loaded whole | Document |
| Relationships that are the point, with paths of any length | Graph |
| A history that must be replayed or audited | Event log |
| History scanned and aggregated in bulk | Columnar warehouse or lakehouse |
| Numbers for a model | Arrays and dataframes |

Large systems use several at once, with the event log or the operational database as the system of record, and everything else derived from it.

:::exercise
id: data-models
title: A star schema, a hierarchy and an event log
--- prompt
Write three functions. The first two receive an open `sqlite3` connection.

- `revenue_by_category_month(conn)`: the database holds a star schema: `fact_sales(sale_id, date_id, product_id, quantity, unit_price)`, `dim_product(product_id, name, category)` and `dim_date(date_id, day, month)`, where `month` is text such as `'2026-01'`. Return a list of `(category, month, revenue)` tuples, where revenue is the total of `quantity * unit_price`, sorted by category and then month.
- `ancestors(conn, category_id)`: the table `categories(id, parent_id, name)` holds a tree, with `parent_id` NULL at the root. Return the names of every ancestor of the given category, nearest first. The root has none.
- `replay(events, as_of=None)`: `events` is an event log, in the order the events happened. Each is a dict with a time `t`, a `type` and an `account`; deposits and withdrawals also have an `amount`. Types are `opened` (balance 0), `deposited`, `withdrew` and `closed` (the account disappears). Return a dict of the balances of all open accounts, using only events with `t <= as_of` when `as_of` is given.
--- starter
import sqlite3


def revenue_by_category_month(conn):
    # One total for everything: join the dimensions and group instead.
    return conn.execute("SELECT 'all', 'all', SUM(quantity * unit_price) FROM fact_sales").fetchall()


def ancestors(conn, category_id):
    # Only finds the parent. Keep climbing until you reach the root.
    row = conn.execute(
        "SELECT p.name FROM categories c JOIN categories p ON p.id = c.parent_id WHERE c.id = ?",
        (category_id,),
    ).fetchone()
    return [row[0]] if row else []


def replay(events, as_of=None):
    balances = {}
    for e in events:
        if e["type"] == "deposited":
            balances[e["account"]] = balances.get(e["account"], 0) + e["amount"]
    return balances
--- solution
import sqlite3


def revenue_by_category_month(conn):
    return conn.execute(
        """
        SELECT p.category, d.month, SUM(f.quantity * f.unit_price) AS revenue
        FROM fact_sales f
        JOIN dim_product p ON p.product_id = f.product_id
        JOIN dim_date d ON d.date_id = f.date_id
        GROUP BY p.category, d.month
        ORDER BY p.category, d.month
        """
    ).fetchall()


def ancestors(conn, category_id):
    rows = conn.execute(
        """
        WITH RECURSIVE up(id, parent_id, name, depth) AS (
            SELECT id, parent_id, name, 0 FROM categories WHERE id = ?
            UNION ALL
            SELECT c.id, c.parent_id, c.name, up.depth + 1
            FROM categories c JOIN up ON c.id = up.parent_id
        )
        SELECT name FROM up WHERE depth > 0 ORDER BY depth
        """,
        (category_id,),
    ).fetchall()
    return [name for (name,) in rows]


def replay(events, as_of=None):
    balances = {}
    for e in events:
        if as_of is not None and e["t"] > as_of:
            break
        kind, account = e["type"], e["account"]
        if kind == "opened":
            balances[account] = 0
        elif kind == "deposited":
            balances[account] += e["amount"]
        elif kind == "withdrew":
            balances[account] -= e["amount"]
        elif kind == "closed":
            del balances[account]
    return balances
--- tests
import random
import sqlite3

conn = sqlite3.connect(":memory:")
conn.executescript(
    """
    CREATE TABLE dim_product(product_id INTEGER PRIMARY KEY, name TEXT, category TEXT);
    CREATE TABLE dim_date(date_id INTEGER PRIMARY KEY, day TEXT, month TEXT);
    CREATE TABLE fact_sales(sale_id INTEGER PRIMARY KEY, date_id INTEGER, product_id INTEGER, quantity INTEGER, unit_price REAL);
    INSERT INTO dim_product VALUES (1, 'Laptop', 'Electronics'), (2, 'Headphones', 'Electronics'),
        (3, 'Novel', 'Books'), (4, 'Cookbook', 'Books'), (5, 'Kettle', 'Kitchen');
    INSERT INTO dim_date VALUES (1, '2026-01-05', '2026-01'), (2, '2026-01-20', '2026-01'),
        (3, '2026-02-03', '2026-02'), (4, '2026-02-14', '2026-02');
    INSERT INTO fact_sales VALUES (1, 1, 1, 1, 900.0), (2, 1, 3, 2, 12.0), (3, 2, 2, 3, 60.0),
        (4, 3, 4, 1, 25.0), (5, 3, 3, 1, 12.0), (6, 4, 1, 2, 850.0), (7, 4, 5, 1, 40.0);
    CREATE TABLE categories(id INTEGER PRIMARY KEY, parent_id INTEGER, name TEXT);
    INSERT INTO categories VALUES (1, NULL, 'All'), (2, 1, 'Electronics'), (3, 2, 'Audio'),
        (4, 3, 'Headphones'), (5, 4, 'Wireless headphones'), (6, 1, 'Books'), (7, 6, 'Fiction');
    """
)

got = [tuple(r) for r in revenue_by_category_month(conn)]
expected = [("Books", "2026-01", 24.0), ("Books", "2026-02", 37.0), ("Electronics", "2026-01", 1080.0), ("Electronics", "2026-02", 1700.0), ("Kitchen", "2026-02", 40.0)]
assert len(got) == len(expected), f"Expected one row per (category, month) with sales: {len(expected)} rows, got {len(got)}: {got}"
for g, e in zip(got, expected):
    assert g[0] == e[0] and g[1] == e[1], f"Rows should be sorted by category, then month. Expected {[x[:2] for x in expected]}, got {[x[:2] for x in got]}"
    assert abs(g[2] - e[2]) < 1e-9, f"Revenue for {e[0]} in {e[1]} should be {e[2]} (quantity times unit price), got {g[2]}"

assert list(ancestors(conn, 5)) == ["Headphones", "Audio", "Electronics", "All"], f"Expected ['Headphones', 'Audio', 'Electronics', 'All'], got {ancestors(conn, 5)}"
assert list(ancestors(conn, 7)) == ["Books", "All"], f"Expected ['Books', 'All'], got {ancestors(conn, 7)}"
assert list(ancestors(conn, 1)) == [], "The root category has no ancestors"

events = [
    {"t": 1, "type": "opened", "account": "A"},
    {"t": 2, "type": "deposited", "account": "A", "amount": 100},
    {"t": 3, "type": "opened", "account": "B"},
    {"t": 4, "type": "withdrew", "account": "A", "amount": 30},
    {"t": 5, "type": "deposited", "account": "B", "amount": 50},
    {"t": 6, "type": "closed", "account": "A"},
    {"t": 7, "type": "deposited", "account": "B", "amount": 25},
]
assert replay(events) == {"B": 75}, f"After every event, only B is open, with 50 + 25 = 75. Got {replay(events)}"
assert replay(events, as_of=4) == {"A": 70, "B": 0}, f"As of t = 4, A holds 100 - 30 = 70 and B was just opened. Got {replay(events, as_of=4)}"
assert replay(events, as_of=0) == {}, "Before the first event, there are no accounts"

rng = random.Random(3)
log, open_accounts, t = [], {}, 0
for _ in range(400):
    t += 1
    if not open_accounts or rng.random() < 0.1:
        name = f"acct{t}"
        log.append({"t": t, "type": "opened", "account": name})
        open_accounts[name] = 0
    elif rng.random() < 0.05:
        name = rng.choice(sorted(open_accounts))
        log.append({"t": t, "type": "closed", "account": name})
        del open_accounts[name]
    else:
        name = rng.choice(sorted(open_accounts))
        amount = rng.randint(1, 50)
        kind = "deposited" if rng.random() < 0.6 else "withdrew"
        log.append({"t": t, "type": kind, "account": name, "amount": amount})
        open_accounts[name] += amount if kind == "deposited" else -amount
assert replay(log) == open_accounts, "Replaying a long random log should rebuild exactly the final balances"
--- hint
For the star schema, `JOIN` each dimension on its key, then `GROUP BY p.category, d.month` and `ORDER BY` the same columns. For the hierarchy, either loop in Python, following `parent_id` until it is NULL, or use `WITH RECURSIVE`, starting from the category and joining each row to its parent. For the replay, stop at the first event after `as_of`.
:::

:::quiz
Q: Which of these is an analytical (OLAP) workload?
+ Total revenue by region for each month of the past three years
- Fetching a user's profile when they log in
- Recording a payment as it happens
- Updating the stock count when an order is placed
E: Analytical queries scan many rows, read a few columns and aggregate them.

Q: A sales table stores each product's category name in every row, instead of a category id. What is the main risk?
+ Renaming a category means updating many rows
- Queries can no longer filter by category without a join
- The table can no longer be joined to anything
- Category names can't be indexed
E: Any row that's missed leaves the data inconsistent. That is the trade-off of denormalisation: faster reads, harder and riskier writes.

Q: Which data fits the document model best?
+ A user profile with nested lists of addresses and preferences, always loaded as a whole
- A social network in which users follow each other
- A ledger of payments between accounts that must always balance
- A sales history that analysts aggregate by month and region
E: Documents suit self-contained trees. Many-to-many relationships push you towards relational or graph models.

Q: Why is an event log so useful for building training data?
+ Features can be rebuilt as they were at any moment
- Event logs are smaller than tables of current state
- Event logs never need to change their format over time
- Replaying events is faster than reading the current table
E: Replaying events up to the moment of each prediction gives point-in-time correct features.

Q: What does "schema-on-read" mean?
+ The structure is interpreted when the data is read
- The database has no schema at all, so nothing can be said about what it contains
- The schema is checked on every write
- Only the administrator can read the schema
E: It's like dynamic typing: the schema still exists, but it lives in the code that reads the data. That code must handle every shape the data has ever had.

Q: In a star schema, what does a row of the fact table usually hold?
+ One event, such as a sale, with its numbers
- A description of a product, a customer or a calendar date
- A summary of a month of sales in one of the shops
- The schema of the dimension tables
E: Fact tables are long and narrow, and dimension tables describe the who, what, where and when of each fact. Each fact holds keys into them.
:::
