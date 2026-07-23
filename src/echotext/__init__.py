"""
echotext - Text Similarity Analysis

Find echoes in your text data. A package for text similarity analysis using TF-IDF
vectorization and cosine similarity, with a fluent API for finding similar pairs,
clustering, and cross-group comparisons.
"""

from echotext.view_diff import view_diff
from echotext.functions import (
    # Data preparation class
    PreparedData,
    # Result classes
    SimilarPairs,
    Clusters,
    CrossGroupMatches,
    # Core functions
    normalize_text,
    vectorize_text,
    find_similar_pairs,
    find_clusters,
    find_cross_group_matches,
    apply_filters,
    prepare_data,
    analyze_similarity
)

__all__ = [
    # Data preparation class
    'PreparedData',
    # Result classes
    'SimilarPairs',
    'Clusters',
    'CrossGroupMatches',
    # Core functions
    'normalize_text',
    'vectorize_text',
    'find_similar_pairs',
    'find_clusters',
    'find_cross_group_matches',
    'apply_filters',
    'prepare_data',
    'analyze_similarity',
    # viz
    'view_diff'
]

__version__ = '0.1.0'
