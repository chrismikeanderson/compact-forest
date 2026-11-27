# Advanced model behavior

This reference covers implementation and SQL details that can affect memory, performance, and score parity. See the [model guide](model.md) for the public interface and examples.

## Memory and runtime

The default prediction cache holds candidate predictions as float64 only when the full candidate-by-selection matrix is at most 256 MiB. Larger matrices are regenerated in blocks while selecting; this reduces cache memory at the cost of repeated prediction work. Scoring blocks and sampled worker arrays also influence concurrency, using an approximate 512 MiB budget for temporary worker arrays. This estimate excludes the input arrays, fitted candidate trees, and native-library allocations, and a single worker can exceed it for large data. A large candidate pool or selection set can therefore require substantial time and memory even when the retained forest is small.

Prediction validates inputs as float32 and accumulates tree predictions in float64. Serial and threaded scoring both use row chunks of up to 100,000 rows, with a roughly 4 MiB target for each temporary feature slice and a minimum of one row per chunk. Each chunk processes trees in the same order. Trees using every input feature score the row slice directly. Input conversion, prediction outputs, tree internals, and concurrent calls require additional memory. See the [inference investigation](inference-investigation.md).

## SQL scoring details

Database-specific identifier restrictions still apply even when quoted, including Snowflake's 255-character name limit.

Supply an ordered iterable with one unqualified column name per training
feature, in training order. Names must be unique nonempty strings without NUL
characters. Mappings and sets raise `ValueError`. Use `ansi` (default) or
`snowflake` for double-quoted identifiers, or `bigquery` for backtick-quoted
GoogleSQL identifiers. Snowflake resolves quoted identifiers with exact case by default. An
unquoted Snowflake column created as `age` is normally stored as `AGE`.
Session settings can change identifier resolution. For joins or computed values,
alias columns upstream, then supply those aliases in training order:

```sql
WITH features AS (
  SELECT a.age AS "AGE", b.spend * 12 AS "TOTAL_SPEND"
  FROM accounts a JOIN spending b ON a.id = b.id
)
SELECT /* insert expression here */ FROM features
```

Pass native numeric columns. Each SQL split compares against the midpoint
between the greatest float32 value at or below the stored threshold and the
next float32 value. Equality at the midpoint follows ties-to-even. For a
split at `1.0`, those float32 values are `1.0` and
`1 + 2**-23`; their midpoint is `1 + 2**-24`. The input `1 + 2**-25` is below
that midpoint, rounds to `1.0` in Python float32, and takes the left branch in
both Python and SQL.

Routing parity requires the same finite binary64 feature values in SQL and in
the float64 input to Python, a finite float32 conversion in Python, and an
engine that parses the split literals and compares the inputs in binary64.
Decimal and large integer values can undergo different conversions across
engines. Even with identical routes, the final scores can differ by arithmetic
roundoff. Outside these routing conditions, different leaves can produce
materially different scores; this is distinct from arithmetic roundoff.

For direct scoring against a raw table, SQL NULL follows the same fitted branch
as a missing Python feature, including when the split only distinguishes
missing from observed values. The Snowflake and BigQuery dialects also emit
predicates that treat floating-point NaN as missing. The ANSI dialect treats
SQL NULL as missing; use numeric columns for observed values. Where an engine
supports signed infinities and orders them numerically, they take the same
branches as their clipped Python equivalents. Expose boolean columns as
numeric 0/1 where the engine requires it for comparisons. Validate
representative values and boundary cases in the target engine. SQL size and
execution cost grow with the number of tree nodes.

The test suite executes ANSI expressions with numeric values, infinities, and
NULLs in SQLite. It checks Snowflake and BigQuery SQL generation, but live
execution on those engines has not been verified. SQL Server execution and
Snowpark or UDF deployment have not been verified either.
