#!/usr/bin/env python3
"""
Example usage of the text similarity analysis package.

This script demonstrates how to use the analysis package programmatically.
"""

from functions import analyze_similarity, find_cross_group_matches
import pandas as pd


# Example 1: Basic similarity analysis
print("=" * 60)
print("Example 1: Basic Similarity Analysis")
print("=" * 60)

# Create sample data
data = {
    'id': [1, 2, 3, 4, 5, 6],
    'text': [
        'SELECT * FROM users WHERE status = 1',
        'select * from users where status = 1',  # Near duplicate
        'SELECT * FROM orders WHERE total > 100',
        'SELECT name, email FROM users WHERE status = 1',  # Similar to 1
        'INSERT INTO logs VALUES (1, 2, 3)',
        'SELECT * FROM orders WHERE total > 1000'  # Similar to 3
    ],
    'source': ['A', 'A', 'B', 'A', 'C', 'B']
}

df = pd.DataFrame(data)
print(f"\nSample data: {len(df)} rows")
print(df[['id', 'text']].head())

# Run analysis
print("\nRunning similarity analysis...")
results = analyze_similarity(
    df,
    text_column='text',
    similarity_threshold=0.7,
    cluster_threshold=0.8,
    normalize_case=True,
    normalize_whitespace=True,
    normalize_linebreaks=True
)

# Display results
print("\n" + "-" * 60)
print("Statistics:")
print("-" * 60)
print(f"Total items: {results['stats']['total_items']}")
print(f"Unique items: {results['stats']['unique_items']}")
print(f"Duplicate items: {results['stats']['duplicate_items']}")
print(f"Similar pairs: {results['stats']['similar_pairs']}")
print(f"Number of clusters: {results['stats']['num_clusters']}")
print(f"Average cluster size: {results['stats']['avg_cluster_size']:.1f}")

# Show similar pairs
print("\n" + "-" * 60)
print("Similar Pairs:")
print("-" * 60)
for i, pair in enumerate(results['similar_pairs'][:5], 1):
    print(f"\n{i}. Similarity: {pair['similarity']:.4f}")
    print(f"   Text 1 (Index {pair['index_1']}): {pair['text_1'][:80]}")
    print(f"   Text 2 (Index {pair['index_2']}): {pair['text_2'][:80]}")

# Show clusters
print("\n" + "-" * 60)
print("Clusters:")
print("-" * 60)
for cluster in results['clusters'][:5]:
    print(f"\nCluster {cluster['cluster_id']}: {cluster['size']} items")
    print(f"  Avg Similarity: {cluster['avg_similarity']:.4f}")
    print(f"  Range: {cluster['min_similarity']:.4f} - {cluster['max_similarity']:.4f}")
    print(f"  Items:")
    for item in cluster['pairwise_similarities'][:3]:
        text_preview = item['text'][:60] + "..." if len(item['text']) > 60 else item['text']
        print(f"    - Index {item['index']}: {text_preview}")


# Example 2: Cross-group comparison
print("\n\n" + "=" * 60)
print("Example 2: Cross-Group Comparison")
print("=" * 60)

print("\nFinding matches between different sources...")
cross_group_matches = find_cross_group_matches(
    df,
    results['vectors'],
    results['unique_indices'],
    results['unique_texts'],
    grouping_column='source',
    similarity_threshold=0.5,
    top_n_per_item=3
)

print(f"\nFound {len(cross_group_matches)} items with cross-group matches")

# Show cross-group matches
print("\n" + "-" * 60)
print("Cross-Group Matches:")
print("-" * 60)
for i, item in enumerate(cross_group_matches[:3], 1):
    source_text = item['source_text'][:60] + "..." if len(item['source_text']) > 60 else item['source_text']
    print(f"\n{i}. Source: {item['source_group']} (Index {item['source_index']})")
    print(f"   Text: {source_text}")
    print(f"   Matches ({len(item['matches'])}):")

    for j, match in enumerate(item['matches'][:3], 1):
        match_text = match['match_text'][:60] + "..." if len(match['match_text']) > 60 else match['match_text']
        print(f"     {j}. {match['match_group']} → Similarity: {match['similarity']:.4f}")
        print(f"        {match_text}")


# Example 3: Export to CSV
print("\n\n" + "=" * 60)
print("Example 3: Export Results")
print("=" * 60)

# Export clusters using the fluent API
# Note: analyze_similarity returns raw data, so we'd need to refactor this
# For now, showing the pattern if we had a Clusters object:
# clusters_export = clusters.as_df(display_columns=['id', 'source'])

print("\nNote: This example uses analyze_similarity which returns raw data.")
print("For fluent API usage, use find_clusters() directly - see Example 2 and analyze.py")

# Optionally save to CSV
# clusters_df.to_csv('example_clusters.csv', index=False)
# print("\n✓ Saved to example_clusters.csv")

print("\n" + "=" * 60)
print("Example complete!")
print("=" * 60)
