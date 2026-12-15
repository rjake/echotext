# echotext

A Python package for text similarity analysis using TF-IDF vectorization and cosine similarity. Find echoes in your text data - discover similar pairs, clusters, and cross-group matches with a fluent, intuitive API.

## Installation

```bash
pip install echotext
```

Or install in development mode:

```bash
pip install -e .
pip install -e ".[dev]"
```

## Quick Start

```python
import sys
import os
sys.path.insert(0, os.path.join(os.curdir, 'src')) 
import pandas as pd
import echotext as et

# pd.set_option('display.width', 1000)
# pd.set_option('display.max_columns', None)

# Load your data
df = pd.read_csv("./examples/mock-input.csv")

# Prepare data and vectorize
prepared = et.prepare_data(df, text_column='text', identifier_column='id')
prepared.vectorize(
    ngram_range=(1, 3),
    token_pattern=r"[A-Za-z_]\w*|\d+|[^\s\w]"   # identifiers, numbers, and punctuation as tokens
)

# Find clusters
base_clusters = et.find_clusters(prepared, threshold=0.9)
clusters = base_clusters.annotate(groupby_column='source_name', cross_group_column='source_type')

clusters.df.query('not shares_groupby')                          # some group appears 2+ times in the cluster
clusters.df.query('crosses_groups')                          # cluster spans 2+ cross_group values
clusters.filter('shares_groupby', 'crosses_groups')  

clusters.describe()
clusters.df.head(n=2)
#clusters_df = clusters#display_columns=['source', 'category'])

# Find cross-group matches
matches = et.find_cross_group_matches(
    prepared,
    grouping_column='ASSET_CLASS',
    source_group='bi tool',
    top_n_per_item=3
)
matches.describe()
matches.df.head()
matches_export = matches.as_df(display_columns=['category'])

# Find similar pairs with fluent interface
pairs = et.find_similar_pairs(prepared, threshold=0.5)
pairs.describe()
pairs.df.head()

```

## Features

✨ **Fluent Interface** - Chain methods for clean, readable code
🔍 **Similar Pairs** - Find texts that echo each other
📊 **Clustering** - Group similar texts automatically
🔀 **Cross-Group Matching** - Compare across different data sources
📈 **DataFrame Export** - Easy integration with pandas workflows
🎨 **Terminal Display** - Beautiful console summaries

## Core Functions

### `prepare_data(df, text_column, identifier_column=None, **normalization_options)`
Prepare data for analysis: extract text, normalize, and deduplicate.

**Returns:** `PreparedData` instance

### `PreparedData.vectorize(max_features=None, ngram_range=(1, 3))`
Vectorize the prepared text using TF-IDF. Can be called multiple times to re-vectorize with different parameters.

**Returns:** self (for method chaining)

### `find_similar_pairs(prepared, threshold=0.8)`
Find similar pairs of texts based on cosine similarity.

**Args:** `prepared` - PreparedData instance (must be vectorized)

**Returns:** `SimilarPairs` instance with `.display()` and `.as_df()` methods

### `find_clusters(prepared, threshold=0.9)`
Group texts into clusters based on similarity threshold.

**Args:** `prepared` - PreparedData instance (must be vectorized)

**Returns:** `Clusters` instance with `.display()` and `.as_df()` methods

### `find_cross_group_matches(prepared, grouping_column, source_group, ...)`
Find the top N closest matches for each item from items in different groups.

**Args:** `prepared` - PreparedData instance (must be vectorized)

**Returns:** `CrossGroupMatches` instance with `.display()` and `.as_df()` methods

## Result Classes

All analysis functions return result objects that support:

- **`.df`** - Access the underlying DataFrame
- **`.empty`** - Check if results are empty
- **`.display(top_n=10)`** - Pretty-print results to console
- **`.as_df(display_columns=None)`** - Export formatted DataFrame for CSV
- **DataFrame-like operations** - Index with `result['column']`, use `len(result)`, etc.

## Example Workflows

### 1. Analyzing SQL Queries

```python
import echotext as et
import pandas as pd

# Load text data
df = pd.read_csv(...)

# Prepare and vectorize
prepared = et.prepare_data(df, text_column='expression', identifier_column='id')
prepared.vectorize()

# Find and display clusters
clusters = et.find_clusters(prepared, threshold=0.9)

# View in console
clusters.display(top_n=10)

# Export to CSV with additional columns
clusters_df = clusters.as_df(display_columns=['source', 'schema', 'table'])
clusters_df.to_csv('query_clusters.csv', index=False)

# Access underlying data
if not clusters.empty:
    avg_size = clusters['cluster_size'].mean()
    print(f"Average cluster size: {avg_size:.2f}")
```

### 2. Cross-Group Comparison

```python
import echotext as et
import pandas as pd

# Load data with multiple sources
df = pd.read_csv(...)

# Prepare data
prepared = et.prepare_data(df, text_column='expression', identifier_column='id')
prepared.vectorize()

# Find matches between different sources
matches = et.find_cross_group_matches(
    prepared,
    grouping_column='source',
    source_group='production',
    match_group='staging',
    similarity_threshold=0.7,
    top_n_per_item=5
)

# Display summary
matches.display(top_n=10)

# Export with context
matches_df = matches.as_df(display_columns=['schema', 'table'])
matches_df.to_csv('cross_source_matches.csv', index=False)

# Analyze programmatically
for i, row in matches.df.iterrows():
    if row['similarity'] > 0.9:
        print(f"High similarity: {row['source_identifier']} ↔ {row['match_identifier']}")
```

### 3. Finding Similar Pairs

```python
import echotext as et
import pandas as pd

df = pd.read_csv('documents.csv')

# Prepare and vectorize
prepared = et.prepare_data(
    df,
    text_column='content',
    identifier_column='doc_id',
    normalize_case=True,
    normalize_whitespace=True
)
prepared.vectorize(ngram_range=(1, 2))

# Find similar pairs
pairs = et.find_similar_pairs(prepared, threshold=0.85)

# Display and export
pairs.display(top_n=20)
pairs_df = pairs.as_df(display_columns=['title', 'author', 'date'])
pairs_df.to_csv('similar_documents.csv', index=False)
```

## Use Cases

- **SQL Query Analysis**: Find duplicate or similar query logic
- **Product Descriptions**: Identify duplicate listings
- **Code Snippets**: Detect similar code patterns
- **Documentation**: Find redundant or similar content
- **Error Messages**: Group similar error logs
- **Any Text Data**: Compare any text-based content

## Advanced Options

### Text Normalization

```python
prepared = et.prepare_data(
    df,
    text_column='text',
    identifier_column='id',
    normalize_case=True,           # Convert to lowercase
    normalize_whitespace=True,     # Strip and collapse whitespace
    normalize_linebreaks=True      # Normalize line breaks
)
```

### TF-IDF Configuration

```python
prepared.vectorize(
    max_features=5000,      # Limit vocabulary size
    ngram_range=(1, 3)      # Use unigrams, bigrams, and trigrams
)
```

### Cross-Group Filtering

```python
matches = et.find_cross_group_matches(
    prepared,
    grouping_column='source',
    source_group='production',
    match_group='staging',              # Only match against staging
    similarity_threshold=0.5,           # Minimum similarity
    top_n_per_item=10                   # Top 10 matches per item
)
```

## Why echotext?

**Fluent API**: Results are objects with methods, not just raw DataFrames
```python
# Old way
result_df = find_clusters(...)
display_cluster_summary(result_df, df, 'id', top_n=10)
export_df = export_clusters_to_df(result_df, df, 'id', 'text', ['category'])

# New way
clusters = et.find_clusters(...)
clusters.display(top_n=10)
export_df = clusters.as_df(display_columns=['category'])
```

**Backward Compatible**: Classes support DataFrame-like operations
```python
clusters = et.find_clusters(...)
if not clusters.empty:                      # Works like DataFrame
    avg_size = clusters['cluster_size'].mean()  # Index like DataFrame
    print(f"Found {len(clusters)} items")       # len() works
```

**Type-Safe**: IDE autocomplete shows available methods
```python
clusters.  # IDE shows: .display(), .as_df(), .df, .empty
```

## License

MIT License - see LICENSE file for details

## Contributing

Contributions welcome! Please feel free to submit a Pull Request.
