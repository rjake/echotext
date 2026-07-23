# Python Package Structure - Analysis Module

I've refactored the Streamlit app into a Python package structure with the core logic separated from the UI.

## Created Files

```
analysis/
├── __init__.py              # Package initialization and exports
├── functions.py             # Core analysis functions (all business logic)
├── analyze.py              # Interactive console script (no def main())
├── example.py              # Example usage demonstrations
├── requirements.txt        # Package dependencies
└── README.md               # Comprehensive documentation
```

## Key Changes

### 1. **functions.py** - Core Business Logic
All the analysis functions have been extracted:
- `normalize_text()` - Text preprocessing
- `vectorize_text()` - TF-IDF vectorization
- `find_similar_pairs()` - Pairwise similarity detection (returns `SimilarPairs` object)
- `find_clusters()` - Clustering similar texts (returns `Clusters` object)
- `find_cross_group_matches()` - Cross-group comparison (returns `CrossGroupMatches` object)
- `analyze_similarity()` - Main analysis orchestrator
- `prepare_data()` - Data preparation helper
- `apply_filters()` - Filtering helper

**Result Classes** (provide fluent API):
- `SimilarPairs` - Wrapper with `.display()` and `.as_df()` methods
- `Clusters` - Wrapper with `.display()` and `.as_df()` methods
- `CrossGroupMatches` - Wrapper with `.display()` and `.as_df()` methods

### 2. **analyze.py** - Interactive Console Script
**No `def main()` pattern** - the script runs directly:
- Expects a CSV path as command-line argument
- Provides interactive prompts for configuration
- Menu-driven interface for exploration
- Options to view clusters or cross-group matches
- Export functionality built-in

**Usage:**
```bash
python analysis/analyze.py path/to/data.csv
```

The script will interactively:
1. Ask you to select columns (identifier, text, display columns)
2. Configure normalization options (case, whitespace, linebreaks)
3. Set similarity thresholds
4. Run the analysis
5. Show statistics
6. Provide menus to:
   - Explore clusters (summary, details, export)
   - Explore cross-group matches (summary, details, export)
   - Export results to CSV

### 3. **example.py** - Programmatic Usage
Demonstrates how to use the package as a library:
- Basic similarity analysis
- Cross-group comparison
- Exporting results
- All without user interaction

**Usage:**
```bash
python analysis/example.py
```

### 4. **__init__.py** - Package Interface
Exports all public functions for easy importing:
```python
from analysis import analyze_similarity, find_clusters
```

## Installation

```bash
cd sql-vectorization
pip install -r analysis/requirements.txt
```

## Usage Examples

### Interactive Console Mode

```bash
# Run the interactive script
python analysis/analyze.py my_data.csv

# Follow the prompts:
# 1. Select identifier column
# 2. Select text column to analyze
# 3. Select additional display columns
# 4. Configure normalization (y/n questions)
# 5. Set thresholds (numeric inputs)
# 6. Enable cross-group comparison (optional)
# 7. Explore results via menus
# 8. Export to CSV as needed
```

### Programmatic Mode

```python
from analysis import analyze_similarity, find_cross_group_matches
import pandas as pd

# Load data
df = pd.read_csv('your_data.csv')

# Run analysis
results = analyze_similarity(
    df,
    text_column='expression',
    similarity_threshold=0.8,
    cluster_threshold=0.9,
    normalize_case=True,
    normalize_whitespace=True,
    normalize_linebreaks=True
)

# Access results
print(f"Found {results['stats']['num_clusters']} clusters")

# Explore clusters
for cluster in results['clusters'][:5]:
    print(f"Cluster {cluster['cluster_id']}: {cluster['size']} items")

# Cross-group comparison
cross_matches = find_cross_group_matches(
    df,
    results['vectors'],
    results['unique_indices'],
    results['unique_texts'],
    grouping_column='source',
    top_n_per_item=3
)
```

## Migration from Streamlit App

The original `streamlit_app.py` remains unchanged and functional. The analysis package is a **separate, standalone version** that:

1. **Removes UI dependencies** - No Streamlit, Plotly, or HTML diff viewers
2. **Focuses on core logic** - Pure analysis functions
3. **Enables programmatic use** - Can be imported and used in other scripts
4. **Provides console interface** - Interactive but text-based
5. **Simplifies deployment** - Easier to use in batch jobs, notebooks, or other tools

## Comparison: Streamlit vs Package

| Feature | Streamlit App | Analysis Package |
|---------|---------------|------------------|
| UI | Web-based GUI | Interactive console |
| Visualizations | Plotly charts, heatmaps | Text-based summaries |
| Diff viewer | HTML side-by-side | Not included |
| Import & use | No | Yes |
| Dependencies | Heavy (streamlit, plotly) | Light (pandas, sklearn) |
| Deployment | Needs Streamlit server | Runs anywhere |
| Automation | Difficult | Easy |

## Next Steps

You can now:
1. **Use interactively**: Run `python analysis/analyze.py data.csv`
2. **Import as library**: Use in Jupyter notebooks or other scripts
3. **Integrate**: Add to data pipelines or batch processing
4. **Extend**: Add new analysis functions to `functions.py`
5. **Package**: Create a proper pip-installable package with `setup.py`

## Creating a Pip-Installable Package (Optional)

If you want to make this a full pip-installable package, create a `setup.py`:

```python
from setuptools import setup, find_packages

setup(
    name="text-similarity-analysis",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        'pandas>=1.3.0',
        'numpy>=1.21.0',
        'scikit-learn>=1.0.0'
    ],
    entry_points={
        'console_scripts': [
            'analyze-text=analysis.analyze:main',
        ],
    },
)
```

Then install with: `pip install -e .`
