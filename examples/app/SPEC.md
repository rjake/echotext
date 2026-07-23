# CSV Similarity Analyzer - Technical Specification

> **For developers and technical users:** This document explains how the algorithms work, implementation details, and performance considerations. For usage instructions, see **QUICKSTART.md**.

## Overview

The CSV Similarity Analyzer is a Streamlit-based web application that uses natural language processing (NLP) techniques to identify similar text entries in CSV files. It employs TF-IDF (Term Frequency-Inverse Document Frequency) vectorization and cosine similarity to quantify textual similarity.

**Key Design Principles:**
- **Simplicity**: TF-IDF + cosine similarity is well-understood and interpretable
- **Performance**: Handles typical datasets (100-10K rows) in seconds
- **Flexibility**: Works with any text data (SQL, logs, natural language, code)

## Architecture

### Technology Stack

- **Frontend/UI**: Streamlit (Python-based web framework)
- **Data Processing**: pandas, numpy
- **NLP/ML**: scikit-learn (TfidfVectorizer, cosine_similarity)
- **Visualization**: Plotly (interactive charts)
- **Dependency Management**: uv (fast Python package manager)

### Application Flow

```
User Upload CSV
    ↓
Load & Validate Data
    ↓
User Selects Columns (text column + display columns)
    ↓
User Configures Thresholds
    ↓
Extract & Preprocess Text
    ↓
Vectorization (TF-IDF)
    ↓
Similarity Computation (Cosine Similarity)
    ↓
Clustering & Pair Detection
    ↓
Display Results (4 tabs)
    ↓
Export Options (CSV)
```

## Core Components

### 1. Data Loading & Preprocessing

**Function**: Initial data ingestion and validation

**Process**:
1. User uploads CSV via Streamlit file uploader
2. pandas reads CSV into DataFrame
3. User selects:
   - Primary column for similarity analysis (text_column)
   - Additional columns for context display (display_columns)
4. Extract text column and drop null/empty values
5. Convert all values to string type
6. Track original DataFrame indices for later reference

**Key Considerations**:
- Handles missing/null values by dropping them
- Preserves original indices for result mapping
- Supports any text-based column

### 2. Text Vectorization

**Function**: Convert text into numerical vectors for mathematical comparison

**Method**: TF-IDF (Term Frequency-Inverse Document Frequency)

**Implementation**:
```python
vectorizer = TfidfVectorizer(
    max_features=max_features,      # Limit vocabulary size
    ngram_range=(ngram_min, ngram_max),  # Word sequence length
    lowercase=True,                  # Normalize to lowercase
    strip_accents='unicode'          # Remove accents
)
vectors = vectorizer.fit_transform(texts)
```

**TF-IDF Explained**:

**Term Frequency (TF)**:
- Measures how often a word appears in a document
- Formula: `TF(word, doc) = count(word in doc) / total words in doc`
- Higher frequency → more important to that document

**Inverse Document Frequency (IDF)**:
- Measures how rare/common a word is across all documents
- Formula: `IDF(word) = log(total documents / documents containing word)`
- Rare words get higher scores (more discriminative)

**TF-IDF Score**:
- `TF-IDF(word, doc) = TF(word, doc) × IDF(word)`
- Balances word frequency with rarity
- Common words (the, and, is) get low scores
- Important domain-specific words get high scores

**N-grams**:
- Sequences of N consecutive words
- `ngram_range=(1, 3)` means:
  - 1-grams: individual words ("SELECT", "FROM", "WHERE")
  - 2-grams: word pairs ("SELECT *", "FROM table")
  - 3-grams: word triples ("SELECT * FROM")
- Captures phrases and word order
- Critical for SQL, code, or structured text

**Result**:
- Sparse matrix: `[num_documents × num_features]`
- Each document represented as vector of TF-IDF scores
- Most values are zero (sparse) - only non-zero for words present

### 3. Similarity Computation

**Function**: Quantify how similar two text vectors are

**Method**: Cosine Similarity

**Formula**:
```
cosine_similarity(A, B) = (A · B) / (||A|| × ||B||)
```

Where:
- `A · B` = dot product of vectors A and B
- `||A||` = magnitude (length) of vector A
- `||B||` = magnitude (length) of vector B

**Interpretation**:
- **1.0**: Identical vectors (same text or equivalent)
- **0.9-0.99**: Nearly identical (minor differences)
- **0.7-0.89**: Very similar (same structure, some variations)
- **0.5-0.69**: Moderately similar (common themes/patterns)
- **0.3-0.49**: Somewhat similar (some overlap)
- **0.0-0.29**: Different (little to no similarity)
- **0.0**: Completely different (no shared terms)

**Why Cosine Similarity?**:
- Measures angle between vectors, not magnitude
- Robust to document length differences
- Range [0, 1] is intuitive
- Efficient computation with sparse matrices
- Standard in text similarity tasks

**Implementation**:
```python
similarity_matrix = cosine_similarity(vectors)
# Returns: [num_documents × num_documents] matrix
# similarity_matrix[i][j] = similarity between doc i and doc j
```

### 4. Similar Pairs Detection

**Function**: Identify pairs of texts above similarity threshold

**Algorithm**:
```python
for i in range(num_texts):
    for j in range(i+1, num_texts):  # Upper triangle only
        similarity = similarity_matrix[i][j]
        if similarity >= threshold:
            store_pair(i, j, similarity, text_i, text_j)
```

**Key Features**:
- Iterates upper triangle of similarity matrix (avoids duplicates)
- Filters by user-defined threshold
- Stores original indices for DataFrame lookups
- Sorts results by similarity (descending)

**Output Structure**:
```python
{
    'index_1': original_df_index,
    'index_2': original_df_index,
    'similarity': float (0-1),
    'text_1': original_text,
    'text_2': original_text
}
```

**Complexity**: O(n²) where n = number of unique texts

### 5. Clustering

**Function**: Group similar texts into clusters

**Algorithm**: Greedy single-pass clustering

```python
assigned = set()
clusters = []

for i in range(num_texts):
    if i in assigned:
        continue

    # Start new cluster with text i
    cluster = [i]
    assigned.add(i)

    # Find all texts similar to i
    for j in range(i+1, num_texts):
        if j not in assigned and similarity_matrix[i][j] >= threshold:
            cluster.append(j)
            assigned.add(j)

    clusters.append(cluster)
```

**Characteristics**:
- **Single-link clustering**: Items only need to be similar to one cluster member
- **Greedy**: First item becomes cluster representative
- **Non-overlapping**: Each item belongs to exactly one cluster
- **Order-dependent**: Results may vary with input order

**Advantages**:
- Fast: O(n²) complexity
- Simple to understand
- Works well for clear groupings

**Limitations**:
- May merge clusters with chain effects
- Sensitive to first item selected
- Not optimal for overlapping concepts

**Alternative Approaches** (not implemented):
- Complete-link: All items must be similar to all cluster members
- Average-link: Items similar to cluster centroid
- DBSCAN: Density-based clustering
- Hierarchical: Build dendrogram of similarities

**Output Structure**:
```python
{
    'cluster_id': int,
    'size': int (number of items),
    'indices': list of original DataFrame indices,
    'texts': list of text strings
}
```

### 6. Visualization Components

#### A. Similarity Heatmap

**Purpose**: Visual representation of similarity matrix

**Implementation**:
- Plotly heatmap with color scale
- Red-Yellow-Green gradient (0.0 → 0.5 → 1.0)
- Limited to top N items (default 50) for readability
- Hover shows exact similarity scores

**Interpretation**:
- Diagonal: Always 1.0 (item compared to itself)
- Symmetric: similarity(A,B) = similarity(B,A)
- Hot colors (green): High similarity
- Cool colors (red): Low similarity

**Use Case**: Identify clusters visually, spot patterns

#### B. Similarity Distribution Histogram

**Purpose**: Show distribution of similarity scores across all pairs

**Features**:
- 50 bins for granularity
- X-axis: Similarity score (0-1)
- Y-axis: Count of pairs

**Insights**:
- Bimodal distribution: Clear similar/dissimilar groups
- Skewed right: Mostly dissimilar pairs
- Skewed left: Many similar pairs (possible duplicates)

#### C. Cluster Size Bar Chart

**Purpose**: Show size distribution of clusters

**Features**:
- Top 20 clusters by size
- Color gradient by size
- Interactive hover details

**Insights**:
- Large clusters: Common patterns or duplicates
- Many size-1 clusters: Unique items
- Few large clusters: Strong groupings

### 7. Result Display & Export

#### Display Modes

**Overview Tab**:
- Metrics: Total items, pairs, clusters, avg cluster size
- Top 5 similar pairs with full context
- Top 5 largest clusters with samples

**Similar Pairs Tab**:
- Full list of pairs above threshold
- Search functionality (filters text)
- Top N selector
- Side-by-side comparison with all selected columns
- Original DataFrame indices for reference

**Clusters Tab**:
- All clusters filtered by minimum size
- Full DataFrame view with all columns
- Scrollable table format
- Shows cluster metadata

**Visualizations Tab**:
- Three interactive charts
- Adjustable parameters (heatmap size)
- Hover for details

#### Export Format

**Similar Pairs CSV**:
```csv
index_1,index_2,similarity,text_1,text_2,[display_col_1_1],[display_col_1_2],...
0,5,0.95,"text A","text B","val_A_col1","val_B_col1",...
```

**Clusters CSV**:
```csv
cluster_id,cluster_size,item_index,text_column,[display_columns...]
1,15,0,"text A","val_col1","val_col2",...
1,15,5,"text B","val_col1","val_col2",...
```

## Configuration Parameters

### Similarity Threshold (Pairs)

**Range**: 0.0 - 1.0
**Default**: 0.8
**Purpose**: Minimum similarity to consider items as a pair

**Guidelines**:
- **0.95-1.0**: Near-duplicates only
- **0.85-0.94**: Same pattern, minor variations
- **0.70-0.84**: Similar structure, some differences
- **0.50-0.69**: Common themes, notable differences
- **< 0.50**: Broad matching (may include false positives)

**Impact**:
- Higher → Fewer, more precise pairs
- Lower → More pairs, possible noise

### Cluster Threshold

**Range**: 0.0 - 1.0
**Default**: 0.9
**Purpose**: Minimum similarity to group items in a cluster

**Guidelines**:
- Usually 0.05-0.10 higher than pair threshold
- Higher → Tighter, more homogeneous clusters
- Lower → Broader, more diverse clusters

**Impact**:
- Higher → More clusters, smaller sizes
- Lower → Fewer clusters, larger sizes

### N-gram Range

**Range**: (min, max) where 1 ≤ min ≤ max ≤ 5
**Default**: (1, 3)
**Purpose**: Control word sequence length

**Examples**:
- **(1, 1)**: Only individual words (bag of words)
- **(1, 2)**: Words + word pairs
- **(1, 3)**: Words + pairs + triples (default)
- **(2, 3)**: Only pairs and triples (ignores single words)
- **(3, 3)**: Only triples (very specific)

**Trade-offs**:
- Larger range → More features, captures phrases
- Larger range → More memory, slower computation
- SQL/code → Use (1, 3) or (1, 4)
- Natural language → Use (1, 2)

### Max Features

**Range**: 0 (unlimited) or positive integer
**Default**: 0 (unlimited)
**Purpose**: Limit vocabulary size for performance

**Guidelines**:
- 0: Unlimited (best accuracy, slower for large datasets)
- 5000: Good balance for most datasets
- 10000: Large datasets with rich vocabulary
- 1000: Quick analysis, less precision

**Impact**:
- Limit → Faster computation, less memory
- Limit → May miss rare but important terms
- Keeps most frequent/important terms

## Performance Considerations

### Time Complexity

- **Vectorization**: O(n × m) where n=documents, m=avg words
- **Similarity Matrix**: O(n² × f) where f=features
- **Pair Detection**: O(n²)
- **Clustering**: O(n²)

**Overall**: O(n²) - quadratic in number of documents

### Space Complexity

- **TF-IDF Matrix**: O(n × f) but sparse (efficient storage)
- **Similarity Matrix**: O(n²) - full matrix
- **Results**: O(p) where p=number of pairs found

### Optimization Strategies

1. **Limit max_features**: Reduce feature count
2. **Filter duplicates early**: Remove exact duplicates before vectorization
3. **Increase thresholds**: Fewer pairs to store/display
4. **Batch processing**: Process large files in chunks
5. **Heatmap limit**: Show subset of similarity matrix

### Scalability

**Small datasets** (< 1000 items):
- No optimization needed
- Full features, low thresholds
- All visualizations

**Medium datasets** (1000-10000 items):
- Consider max_features=5000
- Higher thresholds (0.8+)
- Limit heatmap to 50 items

**Large datasets** (10000+ items):
- max_features=1000-5000
- High thresholds (0.85+)
- Consider preprocessing/sampling
- Limit visualizations

## Use Case Analysis

Understanding why different use cases require different configurations.

### SQL Query Deduplication

**Why it works**: SQL has structured syntax with repeating keywords (SELECT, FROM, WHERE, CASE WHEN). N-grams (1-3) capture these patterns effectively.

**Key parameters**:
- High threshold (0.85-0.90): SQL queries should match structure closely
- N-gram range (1, 3): Captures SQL keywords and short phrases
- Large feature set: SQL vocabulary is extensive

**Technical insight**: Similar queries differ mainly in table/column names and literal values. TF-IDF weights structural keywords highly, making similarity detection effective even with different entity names.

### Customer Feedback Analysis

**Why it works**: Natural language has varied expression but common themes. Lower thresholds catch paraphrased feedback.

**Key parameters**:
- Medium threshold (0.65-0.75): Allows for paraphrasing
- N-gram range (1, 2): Captures common phrases without overfitting
- Smaller feature set: Natural language is more varied

**Technical insight**: Customers express the same issue differently. "App crashes" vs "application keeps closing" have different words but similar meaning. TF-IDF still captures shared domain terms (crash, close, error).

### Log Message Pattern Discovery

**Why it works**: Log messages follow templates with variable components (IDs, timestamps, values). Clustering reveals underlying patterns.

**Key parameters**:
- Medium-high threshold (0.70-0.80): Template structure should match
- N-gram range (1, 3): Captures log message structure
- Max features (5000): Performance optimization for large volume

**Technical insight**: Logs like "Error 500 on /api/users/123" and "Error 500 on /api/users/456" are highly similar despite different IDs. TF-IDF downweights variable components (numbers) and highlights structural patterns (Error, api, users).

## Implementation Details

### Session State Management

Streamlit's session state persists data across UI reruns without recomputation:

- **Original data**: DataFrame, upload flag
- **Analysis results**: Pairs, clusters, vectors, similarity matrix
- **Configuration**: Selected columns, thresholds

This enables instant tab switching and interactive filtering without re-running expensive computations.

### Error Handling Strategy

**Graceful degradation**: App continues functioning even with missing/invalid data
- Missing DataFrame indices → Display text, skip metadata
- Invalid CSV → Clear error message, prompt to re-upload
- Memory limits → Suggest max_features reduction

**User feedback**: All errors display actionable messages in UI rather than technical stack traces

## Algorithmic Alternatives

Current implementation uses TF-IDF + cosine similarity + greedy clustering for speed and simplicity. Alternative approaches for different requirements:

### Advanced Similarity Methods
- **Word embeddings** (Word2Vec, GloVe): Captures semantic meaning, not just word overlap
- **Sentence transformers** (BERT): State-of-art semantic similarity, but computationally expensive
- **Character n-grams**: Better for fuzzy matching with typos/variations

### Clustering Alternatives
- **DBSCAN**: Density-based, no cluster count needed, handles noise
- **Hierarchical**: Creates dendrogram, visualizes similarity hierarchy
- **K-means**: Fast, requires predefined cluster count

### Performance Optimizations
- **Approximate nearest neighbors** (FAISS, Annoy): Sub-linear similarity search
- **MinHash/LSH**: Fast approximate similarity for large scale
- **Parallel processing**: Vectorization and similarity in parallel

**Trade-offs**: Current approach balances accuracy, interpretability, and performance for typical CSV sizes (100-10000 rows). Alternatives offer benefits for specific scenarios but add complexity.

## References

### Key Algorithms

- **TF-IDF**: Salton & McGill (1983)
- **Cosine Similarity**: Standard vector space model
- **Scikit-learn**: Pedregosa et al. (2011)

### Documentation

- Streamlit: https://docs.streamlit.io
- Scikit-learn TfidfVectorizer: https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html
- Cosine Similarity: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.cosine_similarity.html
- Plotly: https://plotly.com/python/
