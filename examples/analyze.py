#!/usr/bin/env python3
"""
Text similarity analysis script.

Configure the parameters below and run:
    python analyze.py
"""

import pandas as pd

from functions import (
    find_clusters,
    find_cross_group_matches,
    find_similar_pairs,
    prepare_data
)

# ============================================================================
# CONFIGURATION - Manually set these parameters
# ============================================================================

# ============================================================================
# ANALYSIS - No need to modify below
# ============================================================================



# Main script
# File path
CSV_PATH = "examples/data/....csv"

# Output settings
CROSS_GROUP_OUTPUT =   # Output filename
SHOW_TOP_CLUSTERS = 3             # Number of top clusters to display

df = pd.read_csv(CSV_PATH)
print("\n".join(df.columns))

# Step 1: Prepare data
prepared = prepare_data(
    df,
    text_column="QUERY_TEXT",
    identifier_column="UNIQUE_ID"
)
print(f"Prepared {len(prepared.unique_texts)} unique texts from {prepared.original_count} total items")

# Step 2: Vectorize text
prepared.vectorize()

# Step 3: Find similar pairs
similar_pairs = find_similar_pairs(prepared, threshold=0.8)

# Step 4: Find clusters
clusters_df = find_clusters(prepared, threshold=0.9)

num_clusters = clusters_df['cluster_id'].nunique() if not clusters_df.empty else 0
print(f"   Found {num_clusters} clusters")

print("\nAnalysis complete!")

# Calculate statistics
print("Statistics")
{
    'total_items': prepared.original_count,
    'unique_items': len(prepared.unique_texts),
    'duplicate_items': prepared.original_count - len(prepared.unique_texts),
    'similar_pairs': len(similar_pairs),
    'num_clusters': num_clusters,
    'avg_cluster_size': clusters_df['cluster_size'].mean() if not clusters_df.empty else 0,
    'max_cluster_size': clusters_df['cluster_size'].max() if not clusters_df.empty else 0
}


# Display cluster summary
if not clusters_df.empty:
    print(clusters_df.head(SHOW_TOP_CLUSTERS))

# Export clusters
print("Exporting Clusters")
# clusters_df.to_csv("examples\\data\\output-clusters.csv", index=False)

# Cross-group analysis

cross_group_matches_df = find_cross_group_matches(
    prepared,
    grouping_column="SRC",
    source_group="query history",
    similarity_threshold=0.8,
    top_n_per_item=3
)
num_source_items = cross_group_matches_df['source_id'].nunique() if not cross_group_matches_df.empty else 0
print(f"Found {num_source_items} source items with {len(cross_group_matches_df)} total cross-group matches")

# Display cross-group summary
if not cross_group_matches_df.empty:
    print(cross_group_matches_df.head(SHOW_TOP_CLUSTERS))

    # Export cross-group matches
    print("Exporting Cross-Group Matches")
    # cross_group_matches_df.to_csv("examples\\data\\output-cross_group_matches.csv", index=False)

print("\nAnalysis complete!")
