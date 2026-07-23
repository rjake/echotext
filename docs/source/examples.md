---
jupytext:
  text_representation:
    format_name: myst
kernelspec:
  display_name: Python 3
  name: python3
---

# Examples

This page contains executable examples of using sql-parser for various SQL parsing scenarios. All code blocks are executed during documentation build, so outputs are always up-to-date!

## Quick Start

Let's start with a look at what sql-parser can do:

```{code-cell} ipython3
from sql_parser import parse_sql
from sql_parser import trace_lineage_by_column

# Parse a SQL query with JOINs and WHERE clauses
df = parse_sql(
    """
    select
        c.id as customer_id,
        c.name as customer_name,
        count(o.*) as order_count
    from
        prod.customer_info.customers c
        join prod.order_info.order_summary o on c.id = o.customer_id
    where
        c.state = 'PA'
        and o.order_date >= current_date() - 90
    """,
    query_id="quick_start"
)

# Display the key columns
df[['source_schema', 'source_table', 'source_column', 'clause', 'target_column', 'ordinal_position']]
```

You can see how the parser extracts:
- **Source information**: schema, table, and column names
- **Clause types**: SELECT, WHERE, JOIN
- **Target columns**: output column names with ordinal positions
- **Special handling**: `count(o.*)` is properly tracked to `order_summary` table

## Basic SELECT Queries

### Simple SELECT

```{code-cell} ipython3
from sql_parser import parse_sql

sql = "SELECT customer_id, name FROM customers"
result = parse_sql(sql, query_id="simple")

result[["target_column", "source_table", "source_column"]]
```

### SELECT with Aliases

```{code-cell} ipython3
sql = """
SELECT
    c.id as customer_id,
    c.fname as first_name,
    c.lname as last_name
FROM customers c
"""

result = parse_sql(sql, query_id="aliases")
result[["source_table", "source_column", "target_column"]]
```

## Working with JOINs

### Inner Join

```{code-cell} ipython3
sql = """
SELECT
    o.order_id,
    c.customer_name,
    p.product_name
FROM orders o
INNER JOIN customers c ON o.customer_id = c.id
INNER JOIN products p ON o.product_id = p.id
"""

result = parse_sql(sql, query_id="joins")

# View all expressions including JOIN conditions
result[["clause", "expression", "source_column_path", "target_column_path"]].head(10)
```

## Common Table Expressions (CTEs)

### Simple CTE

```{code-cell} ipython3
sql = """
WITH recent_orders AS (
    SELECT customer_id, order_date, amount
    FROM orders
    WHERE order_date >= '2024-01-01'
)
SELECT customer_id, SUM(amount) as total
FROM recent_orders
GROUP BY customer_id
"""

result = parse_sql(sql, query_id="simple_cte")
result[["source_table", "source_column", "clause", "target_column"]].head(10)
```

Notice how:
- The CTE `recent_orders` is tracked as a source table (with `<>` brackets in the path)
- Columns flow from base `orders` table → `recent_orders` CTE → final output

### Multiple CTEs

```{code-cell} ipython3
sql = """
WITH
customer_totals AS (
    SELECT customer_id, SUM(amount) as total
    FROM orders
    GROUP BY customer_id
),
high_value AS (
    SELECT customer_id, total
    FROM customer_totals
    WHERE total > 1000
)
SELECT
    c.name,
    h.total
FROM customers c
JOIN high_value h ON c.id = h.customer_id
"""

result = parse_sql(sql, query_id="multi_cte")

# Show the lineage through multiple CTEs
select_rows = result.query('clause == "SELECT"')
select_rows[["source_table", "source_column", "target_table", "target_column"]]
```

This shows how the parser traces through nested CTEs:
- `orders` → `customer_totals` → `high_value` → final output

## UNION Queries

### Basic UNION

```{code-cell} ipython3
sql = """
SELECT customer_id, name FROM active_customers
UNION ALL
SELECT customer_id, name FROM archived_customers
"""

result = parse_sql(sql, query_id="basic_union")

# Shows both source tables
print("Source tables:", result["source_table"].unique())
print("\nColumn details:")
result[["source_table", "source_column", "target_column", "union_branch"]]
```

### UNION with Column Normalization

This is a **critical feature** - sql-parser normalizes column names across UNION branches by position:

```{code-cell} ipython3
sql = """
SELECT last_nm as last_name, first_nm as first_name
FROM customers_legacy
UNION ALL
SELECT last_name, first_name
FROM customers_new
"""

result = parse_sql(sql, query_id="union_normalize")

# Output uses first branch's column names
print("Target columns:", result["target_column"].unique())

# But traces to different source columns
print("\nLegacy branch:")
legacy = result[result["source_table"] == "customers_legacy"]
legacy[["source_column", "target_column"]]

print("\nNew branch:")
new = result[result["source_table"] == "customers_new"]
new[["source_column", "target_column"]]
```

Notice how the output column names come from the **first** UNION branch (`last_name`, `first_name`), but the parser correctly traces to different source column names (`last_nm`, `first_nm` vs `last_name`, `first_name`)!

## Schema-Qualified Tables

```{code-cell} ipython3
sql = """
SELECT
    tb1.id,
    tb1.name,
    tb2.value
FROM prod.schema1.table1 tb1
JOIN staging.schema2.table2 tb2 ON tb1.id = tb2.id
"""

result = parse_sql(sql, query_id="schemas")

# Shows both schema and table names
result[["source_schema", "source_table", "source_column"]].drop_duplicates()
```

## Advanced Features

### Identifying Base and Final Paths

The `identify_base_and_final_paths` function traces columns through CTEs to find their original source and ultimate destination:

```{code-cell} ipython3
from sql_parser import identify_base_and_final_paths

sql = """
WITH orders_summary AS (
    SELECT customer_id, SUM(amount) as total
    FROM orders
    GROUP BY customer_id
)
SELECT customer_id, total
FROM orders_summary
WHERE total > 500
"""

result = parse_sql(sql, query_id="base_final")
result = identify_base_and_final_paths(result)

result[["source_column_path", "base_source_path", "final_target_path", "terminal_ind"]].head(5)
```

The `terminal_ind` flag shows which rows represent terminal uses (WHERE clauses, final outputs, etc.).

### Filtering Results

```{code-cell} ipython3
# Parse a complex query
sql = """
SELECT
    customer_id,
    name,
    COUNT(*) as order_count,
    'active' as status
FROM orders
GROUP BY customer_id, name
"""

result = parse_sql(sql, query_id="filtering")

# Get only SELECT clause columns
select_only = result[result["clause"] == "SELECT"]
print("SELECT columns:")
print(select_only[["source_column", "target_column"]])

# Get columns with transformations
print("\nColumns with calculations:")
calculated = result[result["source_column"] == "<star>"]
print(calculated[["expression", "target_column"]])
```

## Visualization

### Text-based Lineage Trace

```{code-cell} ipython3
from sql_parser import parse_sql
from sql_parser import trace_lineage_by_column

sql = """
WITH customer_totals AS (
    SELECT customer_id, SUM(amount) as total
    FROM orders
    GROUP BY customer_id
)
SELECT c.name, ct.total
FROM customers c
JOIN customer_totals ct ON c.id = ct.customer_id
"""

result = parse_sql(sql, query_id="trace")
lineage_text = trace_lineage_by_column(result)
print(lineage_text)
```

This shows the complete flow of each column through the query transformations!

---

**Note**: For more examples and the Mermaid flowchart visualization, check out the [full examples in the GitHub repository](https://github.com/yourusername/sql-parser/tree/main/examples).
