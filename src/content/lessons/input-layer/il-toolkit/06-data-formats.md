---
id: data-formats
title: "Data Formats: CSV, JSON, Parquet and Friends"
summary: Choose the right file format and avoid the classic traps. CSV pitfalls, JSON Lines for datasets, columnar Parquet for analytics, shards for training at scale, and safe formats for model weights.
minutes: 18
xp: 70
tags: toolkit, data formats, parquet, csv, json
added: 0.5.0
---

Data spends most of its life in files. The format you pick decides how fast you can read it, how much disk it takes, whether types survive the round trip, and sometimes whether opening a file is safe at all.

## CSV: universal and treacherous

Comma-separated values are plain text that every tool can open. Their weaknesses are just as universal:

- **No types.** Everything is text until a reader guesses. The ZIP code `02134` becomes the number 2134; the product code `1E5` becomes 100000.0; dates arrive as strings in whatever format someone chose.
- **Quoting and separators.** A comma inside a field needs quotes; a stray quote breaks a row. European files often use `;` as separator and `,` as decimal point.
- **Missing values** might be empty, `NA`, `null`, `-` or `999`.
- **Size and speed.** Text is bulky, and you must read every column even if you need one.

When you load CSVs with pandas, be explicit: `dtype={"zip": str}`, `parse_dates=["date"]`, `na_values=["", "NA"]`. The exercise practises exactly this.

## JSON and JSON Lines

**JSON** handles nested data such as lists inside records. It's the language of web APIs and configuration files. For datasets, the line-by-line variant **JSON Lines** (`.jsonl`) puts one JSON object per line:

```text
{"prompt": "Translate to French: cat", "completion": "chat"}
{"prompt": "Translate to French: dog", "completion": "chien"}
```

You can stream it, append to it and split it at any line break, which is why LLM fine-tuning and evaluation datasets almost always use it.

## Parquet: columnar storage

Analytics workloads usually read a *few columns* of *many rows*. CSV and JSON store data row by row, so reading one column means reading everything. **Parquet** stores it **column by column**, with types:

- **Column pruning:** read only the columns you ask for.
- **Compression:** values in one column look alike (all dates, all small integers), so they compress extremely well, often 5–10 times smaller than CSV.
- **Predicate pushdown:** each chunk of rows (a *row group*) stores minimum and maximum values, so a query like `date >= '2026-01-01'` can skip whole chunks unread.
- **Types survive:** integers, timestamps with time zones, categoricals and nested data round-trip exactly.

**Apache Arrow** is the matching *in-memory* columnar format: pandas, Polars, DuckDB and Spark can share Arrow data without copying. As a rule of thumb, use Parquet for any tabular data you'll read more than once.

## Formats for training at scale

Training reads data sequentially and in parallel, often from object storage. Instead of millions of tiny files (slow to list and open), large datasets are packed into **shards**: a few thousand files of about 100 MB to 1 GB each, for example tar-based WebDataset shards, TFRecord files, or Parquet files of tokenised text. Each worker streams its own shards. Arrays such as embeddings or tokens are also stored as raw NumPy (`.npy`), Zarr or HDF5 files.

## Model weights: use safetensors

Python's `pickle`, which PyTorch's `.pt` checkpoints are built on, can execute arbitrary code when loaded. (Since version 2.6, `torch.load` accepts only plain weights unless you tell it otherwise.) Opening a pickle from an untrusted source is like running a program from a stranger. The **safetensors** format stores only tensors and metadata, so loading one can't run code, and it's fast because it can be memory-mapped. Prefer it whenever you share or download weights.

:::callout tip A quick decision guide
Exchanging a small table with a person: CSV. Records with nesting, or LLM datasets: JSON Lines. Anything analytical you'll read repeatedly: Parquet. Huge training sets: sharded files in object storage. Model weights: safetensors.
:::

:::exercise
id: toolkit-csv-types
title: Load a CSV without losing information
--- prompt
Write `load_orders(csv_text)` that reads the CSV text below (and others like it) into a pandas DataFrame **without** losing information:

- `zip` must stay a string, keeping leading zeros like `02134`;
- `date` must be parsed as a datetime;
- `amount` must be a float, with empty cells and the text `NA` becoming missing (NaN).

Use `pd.read_csv(io.StringIO(csv_text), ...)` with the right `dtype=`, `parse_dates=` and `na_values=` arguments.

```text
order_id,zip,date,amount
1,02134,2026-03-01,19.99
2,10001,2026-03-02,
3,00501,2026-03-02,NA
```
--- starter
import io
import pandas as pd

def load_orders(csv_text):
    return pd.read_csv(io.StringIO(csv_text))
--- solution
import io
import pandas as pd

def load_orders(csv_text):
    return pd.read_csv(
        io.StringIO(csv_text),
        dtype={"zip": str},
        parse_dates=["date"],
        na_values=["", "NA"],
    )
--- tests
import pandas as pd
text = "order_id,zip,date,amount\n1,02134,2026-03-01,19.99\n2,10001,2026-03-02,\n3,00501,2026-03-02,NA\n"
df = load_orders(text)
assert df["zip"].tolist() == ["02134", "10001", "00501"], "ZIP codes must keep their leading zeros: read them as strings"
assert pd.api.types.is_datetime64_any_dtype(df["date"]), "date should be parsed as a datetime"
assert df["amount"].dtype == float, "amount should be a float column"
assert df["amount"].isna().tolist() == [False, True, True], "Empty cells and NA should both become missing values"
assert df.loc[0, "amount"] == 19.99, "Real amounts are kept"
--- hint
`dtype={"zip": str}` keeps the column as text, `parse_dates=["date"]` converts dates, and `na_values=["", "NA"]` lists the strings that mean "missing".
:::

:::quiz
Q: Why is Parquet much faster than CSV when a query reads 3 columns out of 200?
+ It reads only those 3 columns
- It keeps the whole file in memory
- It uses a faster disk for wide tables
- CSV files can't have 200 columns
E: Parquet stores data column by column, so a reader can skip the columns it doesn't need. Keeping similar values together also compresses very well.

Q: What is JSON Lines?
+ A text file with one JSON object per line
- A JSON file with line numbers
- JSON that has been compressed
- A table format that requires a schema before anything is written
E: Such files can be streamed, appended to and split easily. It's the standard for LLM fine-tuning and evaluation datasets.

Q: A colleague sends a model checkpoint as a pickle file from an unknown source. What's the risk?
+ Loading a pickle can execute arbitrary code
- Pickles are always too large to load
- The weights will be rounded
- Nothing: pickles only contain numbers
E: Prefer safetensors, which only stores tensors and can't run code when loaded.

Q: After loading a CSV, the ZIP code 02134 has become 2134. What went wrong?
+ The column was read as a number
- The file was corrupted
- pandas always drops leading zeros
- ZIP codes must be stored in Parquet
E: Tell the reader the type explicitly: dtype={"zip": str}.
:::
