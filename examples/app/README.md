# CSV Similarity Analyzer - Streamlit App

Interactive web application for vectorizing CSV column values and identifying similar entries using TF-IDF vectorization and cosine similarity.

## Installation

This project uses [uv](https://github.com/astral-sh/uv) for fast dependency management.

Dependencies are configured in `pyproject.toml`. uv will automatically install them when you run the app.

## Running the App

Start the Streamlit web interface:

```bash
uv run streamlit run streamlit_app.py
```

The app will open in your browser at **http://localhost:8501**

## Features

### 📤 Upload & Configure
- Upload CSV files through web interface
- Select column to analyze for similarity
- Choose additional columns to display in results
- Real-time configuration with sliders

### 📊 Four Interactive Views

**1. Overview Tab**
- Key metrics (total items, similar pairs, clusters)
- Top 5 most similar pairs preview
- Largest clusters preview

**2. Similar Pairs Tab**
- Detailed pair-by-pair comparison
- Search functionality
- Side-by-side view with context columns
- Filter and explore results

**3. Clusters Tab**
- Groups of similar items
- Filter by cluster size
- Full dataframe view with all selected columns
- Export cluster data

**4. Visualizations Tab**
- Similarity score distribution histogram
- Cluster size bar chart
- Interactive similarity heatmap

### 📥 Export Results
- Download similar pairs as CSV (includes all selected columns)
- Download clusters as CSV (with cluster IDs and metadata)
- Results include your chosen context columns

## Quick Start

1. **Start the app**
   ```bash
   uv run streamlit run streamlit_app.py
   ```

2. **Upload CSV** - Click "Browse files" in sidebar

3. **Select columns**
   - Choose column to analyze (e.g., "EXPRESSION", "description")
   - Select additional columns to show in results (e.g., "id", "date", "author")

4. **Configure settings**
   - Similarity threshold (0.8 recommended)
   - Cluster threshold (0.9 recommended)

5. **Run analysis** - Click "🚀 Analyze Similarity"

6. **Explore results** - Use the four tabs to view:
   - Overview of findings
   - Similar pairs with context
   - Clusters of duplicate items
   - Visual representations

7. **Export** - Download results with all context columns

## Use Cases

### SQL Query Deduplication
Find duplicate or similar SQL expressions:
- Upload queries CSV
- Select "SQL" or "EXPRESSION" column
- Add columns like "TABLE_NAME", "CREATED_BY"
- Set threshold to 0.85
- Identify redundant logic

### Text Similarity Analysis
Find similar text entries:
- Upload data with text column
- Select description/comment field
- Add metadata columns (id, date, category)
- Adjust threshold based on desired sensitivity
- Export for deduplication

### Pattern Discovery
Find patterns in logs or messages:
- Upload log data
- Select message/error column
- Lower threshold (0.6-0.7) for broader matching
- Identify common patterns
- Group similar issues

## Configuration Settings

### Similarity Threshold (Pairs)
Controls which pairs are considered similar:
- **0.9-1.0**: Nearly identical (minor differences only)
- **0.7-0.9**: Very similar (same structure, different values)
- **0.5-0.7**: Moderately similar (some common patterns)
- **< 0.5**: Low similarity

### Cluster Threshold
Controls grouping into clusters:
- Higher values create tighter, more specific clusters
- Lower values create broader groupings
- Usually set higher than similarity threshold

### Advanced Options
- **N-gram range**: Word sequence length (default: 1-3)
- **Max features**: Limit TF-IDF features for performance (0 = unlimited)

## How It Works

1. **Load Data**: Upload CSV and select column
2. **Vectorization**: Convert text to TF-IDF vectors
   - TF-IDF captures word/phrase importance
   - N-grams capture word sequences
3. **Similarity**: Compute cosine similarity between vectors
   - 1.0 = identical
   - 0.0 = completely different
4. **Analysis**: Find pairs and create clusters
5. **Visualization**: Display results interactively

## Tips

- **Start with high thresholds** (0.8-0.9) and adjust if needed
- **Use additional columns** to provide context for similar items
- **Search functionality** helps find specific patterns in pairs
- **Export results** for sharing or further processing
- **Heatmap** shows overall similarity structure (limit to 20-30 items for readability)
- **Cluster view** groups multiple similar items together

## Troubleshooting

**No similar pairs found:**
- Lower the similarity threshold
- Check if data has enough variation
- Try different n-gram range

**Too many results:**
- Increase similarity threshold
- Use search/filter to narrow down
- Focus on larger clusters

**Performance issues:**
- Use max features limit (try 5000)
- Reduce number of items in heatmap
- Process data in smaller batches

## Project Structure

```
vectorizing_columns/
├── streamlit_app.py      # Main Streamlit application
├── pyproject.toml        # UV dependencies configuration
├── README.md             # This file
├── QUICKSTART.md         # Quick start guide
├── sample_output.csv     # Sample data for testing
└── .venv/                # Virtual environment (managed by uv)
```

## Requirements

- Python >=3.10
- Dependencies (auto-installed by uv):
  - streamlit
  - pandas
  - numpy
  - scikit-learn
  - plotly

## License

This project is for internal use.
