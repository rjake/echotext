---
jupytext:
  text_representation:
    format_name: myst
kernelspec:
  display_name: Python 3
  name: python3
---

# sql-parser Documentation

Enhanced SQL Column Lineage Parser with critical features for data engineering workflows.

```{toctree}
:maxdepth: 2
:caption: Contents

installation
quickstart
examples
<!-- examples_parse_sql_ast -->
api
ast_parser_design
contributing
```

## Features

* **UNION Column Normalization**: Automatically normalizes column names across UNION branches by position
* **Recursive CTE Tracing**: Traces table.column references through CTE definitions, including UNION in CTEs
* **Quoted Identifier Handling**: Properly handles PIVOT columns and reserved keywords with quotes
* **Column Ordinal Position Tracking**: Tracks 1-indexed position of columns in SELECT statements
* **Multiple Expression Tracking**: Tracks expressions across all UNION branches

## Quick Example

```{code-cell} ipython3
from sql_parser import parse_sql, identify_base_and_final_paths

# Parse SQL query
sql = """
SELECT
   id,
   cust_nm as customer_name
FROM customers
WHERE active = true
"""

# Get lineage DataFrame
df = parse_sql(sql, query_id="example")

df[['source_column_path', 'clause', 'target_column_path', 'expression']]
```

<!-- Indices and tables
==================

* {ref}`genindex`
* {ref}`modindex`
* {ref}`search`
-->
