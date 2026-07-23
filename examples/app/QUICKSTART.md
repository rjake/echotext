# Quick Start Guide

Get up and running with the CSV Similarity Analyzer in minutes.

## Starting the App

```bash
uv run streamlit run streamlit_app.py
```

The app opens automatically at **http://localhost:8501**

## 5-Step Workflow

### 1. Upload Your CSV
- Click "Browse files" in the sidebar
- Select a CSV file containing text you want to analyze

**💡 Tip**: Use the example SQL query shown on the welcome screen to generate sample data

### 2. Choose Columns
- **Column to analyze**: The text column to find similarities in
- **Additional columns**: Context columns to display alongside results (IDs, dates, metadata)

### 3. Set Thresholds
- **Similarity threshold** (default 0.8): How similar items must be to show as pairs
  - 0.9-1.0 = Nearly identical
  - 0.7-0.9 = Very similar
  - 0.5-0.7 = Moderately similar
- **Cluster threshold** (default 0.9): How similar items must be to group together

### 4. Run Analysis
Click **🚀 Analyze Similarity** and wait for processing (a few seconds to minutes depending on data size)

### 5. Explore Results

Four interactive tabs provide different views:

**📊 Overview** - Quick summary with top pairs and largest clusters
**🔗 Similar Pairs** - Side-by-side comparison of similar items
**🎯 Clusters** - Groups of similar items with full data
**📈 Visualizations** - Charts, heatmaps, and distributions

## Export Your Findings

Both Similar Pairs and Clusters tabs have download buttons to export results as CSV files with all selected context columns included.

## Quick Tips

✅ **Start high**: Begin with 0.8-0.9 thresholds, lower if you want more matches
✅ **Use context**: Select relevant columns to understand *why* items are similar
✅ **Search & filter**: Use the search box in Similar Pairs to find specific patterns
✅ **SQL auto-detected**: SQL queries get automatic syntax highlighting
✅ **Export early**: Download results to share findings or do further analysis

## Common Use Cases

### Finding Duplicate SQL Logic
Upload SQL expressions → Select expression column → Use high threshold (0.85) → Review clusters

### Deduplicating Text Entries
Upload text data → Select text column + IDs → Use medium threshold (0.7) → Export similar pairs

### Pattern Discovery
Upload log/error messages → Lower threshold (0.6) → Review clusters to identify common issues

## Need More Details?

- **README.md** - Full feature documentation and configuration guide
- **SPEC.md** - Technical details about algorithms and implementation
- **In-app help** - Hover over ⓘ icons for setting explanations

## Troubleshooting

**No results?** → Lower the similarity threshold
**Too many results?** → Raise the similarity threshold or use search/filter
**App slow?** → In Advanced Settings, set "Max features" to 5000
**Index errors?** → These are handled gracefully; results will still display
