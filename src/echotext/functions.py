#!/usr/bin/env python3
"""
Core functions for text similarity analysis using TF-IDF vectorization.
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from echotext.view_diff import view_diff
import re


DEFAULT_TOKEN_PATTERN = r"(?u)\b\w\w+\b"  # sklearn's default: words of 2+ characters


# Data Preparation Class -------------------------------------------------------

class PreparedData:
    """
    Encapsulates prepared data for text similarity analysis.

    This class holds all the intermediate values needed for analysis,
    including the original dataframe, processed text, and optionally
    the vectorized representations.

    Example:
        >>> prepared = prepare_data(df, text_column='text', identifier_column='id')
        >>> prepared.vectorize(ngram_range=(1, 3))
        >>> clusters = find_clusters(prepared, threshold=0.9)
    """

    def __init__(self, df, text_column, identifier_column,
                 unique_texts, unique_original_texts, unique_indices, original_count,
                 unique_members=None):
        """
        Initialize PreparedData.

        Args:
            df: Original DataFrame
            text_column: Name of text column
            identifier_column: Name of identifier column (can be None)
            unique_texts: List of unique normalized texts
            unique_original_texts: List of unique original texts (for display)
            unique_indices: List of original row indices
            original_count: Total count before deduplication
            unique_members: List (aligned with unique_indices) of ALL original row
                indices that share each unique normalized text (None = one row each)
        """
        self._df = df
        self._text_column = text_column
        self._identifier_column = identifier_column
        self._unique_texts = unique_texts
        self._unique_original_texts = unique_original_texts
        self._unique_indices = unique_indices
        self._original_count = original_count
        self._unique_members = unique_members

        # Vectorization results (None until vectorize() is called)
        self._vectors = None
        self._vectorizer = None

    @property
    def df(self):
        """Access to the original DataFrame."""
        return self._df

    @property
    def text_column(self):
        """Name of the text column."""
        return self._text_column

    @property
    def identifier_column(self):
        """Name of the identifier column."""
        return self._identifier_column

    @property
    def unique_texts(self):
        """List of unique normalized texts."""
        return self._unique_texts

    @property
    def unique_original_texts(self):
        """List of unique original texts (for display)."""
        return self._unique_original_texts

    @property
    def unique_indices(self):
        """List of original row indices."""
        return self._unique_indices

    @property
    def unique_members(self):
        """All original row indices behind each unique text (aligned with unique_indices)."""
        return self._unique_members or [[i] for i in self._unique_indices]

    @property
    def original_count(self):
        """Total count before deduplication."""
        return self._original_count

    @property
    def vectors(self):
        """TF-IDF vectors (None if vectorize() not called)."""
        return self._vectors

    @property
    def vectorizer(self):
        """Fitted vectorizer (None if vectorize() not called)."""
        return self._vectorizer

    @property
    def is_vectorized(self):
        """Check if data has been vectorized."""
        return self._vectors is not None

    def vectorize(self, max_features=None, ngram_range=(1, 3), token_pattern=DEFAULT_TOKEN_PATTERN):
        """
        Vectorize the prepared text using TF-IDF.

        This method can be called multiple times to re-vectorize with
        different parameters, enabling quick experimentation.

        Args:
            max_features: Maximum number of features (None = unlimited)
            ngram_range: Tuple of (min_n, max_n) for n-grams
            token_pattern: Regex defining what counts as a token (see TfidfVectorizer)

        Returns:
            self (for method chaining)
        """
        self._vectors, self._vectorizer = vectorize_text(
            self._unique_texts,
            max_features=max_features,
            ngram_range=ngram_range,
            token_pattern=token_pattern
        )
        return self

    def _validate_vectorized(self):
        """
        Internal validation to ensure vectorize() has been called.

        Raises:
            ValueError: If vectorize() has not been called
        """
        if not self.is_vectorized:
            raise ValueError(
                "Data must be vectorized before analysis. "
                "Call .vectorize() first:\n"
                "  prepared.vectorize(ngram_range=(1, 3))"
            )

    def __repr__(self):
        """String representation for debugging."""
        vectorized = "vectorized" if self.is_vectorized else "not vectorized"
        return (f"PreparedData(texts={len(self._unique_texts)}, "
                f"original={self._original_count}, {vectorized})")


# Result Classes -------------------------------------------------------

class SimilarPairs:
    """Wrapper for similar pairs analysis results."""

    def __init__(self, df, original_df=None, identifier_column=None, text_column=None):
        """
        Args:
            df: DataFrame with similar pairs results
            original_df: Original source DataFrame
            identifier_column: Column name for identifiers
            text_column: Column name for text
        """
        self._df = df
        self._original_df = original_df
        self._identifier_column = identifier_column
        self._text_column = text_column

    @property
    def df(self):
        """Access to the underlying DataFrame."""
        return self._df

    @property
    def empty(self):
        """Check if the result is empty."""
        return self._df.empty

    def __len__(self):
        """Return the number of rows."""
        return len(self._df)

    def __getitem__(self, key):
        """Allow DataFrame-like indexing."""
        return self._df[key]

    def __repr__(self):
        """Return string representation showing the underlying DataFrame."""
        return repr(self._df)

    def __str__(self):
        """Return string representation showing the underlying DataFrame."""
        return str(self._df)

    def describe(self):
        """
        Get summary statistics for similar pairs results.

        Returns:
            Dict containing statistics about the similar pairs
        """
        if self._df.empty:
            return {
                'total_pairs': 0,
                'avg_similarity': 0.0,
                'min_similarity': 0.0,
                'max_similarity': 0.0,
                'identifier_column': self._identifier_column,
                'text_column': self._text_column
            }

        return {
            'total_pairs': len(self._df),
            'avg_similarity': self._df['similarity'].mean(),
            'min_similarity': self._df['similarity'].min(),
            'max_similarity': self._df['similarity'].max(),
            'identifier_column': self._identifier_column,
            'text_column': self._text_column
        }
        
    def diff(self, line = 0, title = None):
        """
        """
        df = self.df
        target_id = df['id_1'][line]
        compare_id = df['id_2'][line]
        similarity = str(df['similarity'][line] * 100)[:4]

        res = view_diff(
            text_1 = df['text_1'][line],
            text_2 = df['text_2'][line],
            label_1 = target_id,
            label_2 = compare_id,
            title = title or f"Row: {line} '{target_id}' vs '{compare_id}' ({similarity}% similar)"
        )

        return res
    
    def diff_by_id(self, id, title = None):
        df = self.df
        line = df.index[df['id_1'] == id][0]
        res = self.diff(line = line, title = title)
        return res


class Clusters:
    """Wrapper for cluster analysis results."""

    def __init__(self, df, original_df=None, identifier_column=None, text_column=None):
        """
        Args:
            df: DataFrame with cluster results
            original_df: Original source DataFrame
            identifier_column: Column name for identifiers
            text_column: Column name for text
        """
        self._df = df
        self._original_df = original_df
        self._identifier_column = identifier_column
        self._text_column = text_column

    @property
    def df(self):
        """Access to the underlying DataFrame."""
        return self._df

    @property
    def empty(self):
        """Check if the result is empty."""
        return self._df.empty

    def __len__(self):
        """Return the number of rows."""
        return len(self._df)

    def __getitem__(self, key):
        """Allow DataFrame-like indexing."""
        return self._df[key]

    def __repr__(self):
        """Return string representation showing the underlying DataFrame."""
        return repr(self._df)

    def __str__(self):
        """Return string representation showing the underlying DataFrame."""
        return str(self._df)

    def describe(self):
        """
        Get summary statistics for cluster results.

        Returns:
            Dict containing statistics about the clusters
        """
        if self._df.empty:
            return {
                'num_clusters': 0,
                'total_items': 0,
                'avg_cluster_size': 0.0,
                'min_cluster_size': 0,
                'max_cluster_size': 0,
                'avg_similarity': 0.0,
                'identifier_column': self._identifier_column,
                'text_column': self._text_column
            }

        # Get cluster-level statistics
        cluster_sizes = self._df.groupby('cluster_id')['cluster_size'].first()
        cluster_similarities = self._df.groupby('cluster_id')['cluster_avg_similarity'].first()

        return {
            'num_clusters': len(cluster_sizes),
            'total_items': len(self._df),
            'avg_cluster_size': cluster_sizes.mean(),
            'min_cluster_size': cluster_sizes.min(),
            'max_cluster_size': cluster_sizes.max(),
            'avg_similarity': cluster_similarities.mean(),
            'identifier_column': self._identifier_column,
            'text_column': self._text_column
        }

    def annotate(self, groupby_column=None, cross_group_column=None):
        """
        Flag clusters using attributes of the underlying source rows.

        Counts use ALL source rows, including exact duplicates that prepare_data
        collapsed into one text. NaN counts as its own distinct value.

        Adds (only for the columns supplied):
            cluster_n_records      source rows in the cluster
            cluster_n_groupby      distinct groupby_column values
            cluster_n_cross_group  distinct cross_group_column values
            shares_groupby         True if some group appears more than once in the cluster
            crosses_groups         True if the cluster spans >1 cross_group_column value

        Returns:
            New Clusters instance (original is unchanged)
        """
        attrs = {k: c for k, c in {'groupby': groupby_column, 'cross_group': cross_group_column}.items() if c}
        if self._df.empty or not attrs:
            return self

        missing = [c for c in attrs.values() if c not in self._original_df.columns]
        if missing:
            raise ValueError(f"Column(s) not found in source DataFrame: {missing}")

        exploded = self._df[['cluster_id', 'source_rows']].explode('source_rows')
        stats = (
            exploded
            .assign(**{k: exploded['source_rows'].map(self._original_df[c]) for k, c in attrs.items()})
            .groupby('cluster_id')
            .agg(cluster_n_records=('source_rows', 'size'),
                 **{f'cluster_n_{k}': (k, lambda s: s.nunique(dropna=False)) for k in attrs})
        )

        flags = {
            'groupby': ('shares_groupby', lambda x: x['cluster_n_records'] > x['cluster_n_groupby']),
            'cross_group': ('crosses_groups', lambda x: x['cluster_n_cross_group'] > 1),
        }
        stale = ['cluster_n_records', 'cluster_n_groupby', 'cluster_n_cross_group', 'shares_groupby', 'crosses_groups']
        d = (
            self._df.drop(columns=stale, errors='ignore')
            .join(stats, on='cluster_id')
            .assign(**{name: f for k, (name, f) in flags.items() if k in attrs})
        )

        return Clusters(d, self._original_df, self._identifier_column, self._text_column)

    def filter(self, *flags):
        """
        Keep only clusters where every named flag column is True.

        Example:
            clusters.annotate(groupby_column='asset_id', cross_group_column='asset_type') \\
                    .filter('shares_groupby', 'crosses_groups')
        """
        d = self._df[self._df[list(flags)].all(axis=1)].reset_index(drop=True)
        return Clusters(d, self._original_df, self._identifier_column, self._text_column)

    def diff_by_cluster_id(self, cluster_id, title = None, biggest_diff_first=True):
        df = self.df
        
        # filter the dataframe for the specific cluster
        cluster_df = df.loc[df['cluster_id'] == cluster_id]
        
        # find the row with the lowest closest_match_score
        # idxmin() returns the index of the first occurrence of the minimum value
        if (biggest_diff_first): 
            target_row_index = cluster_df['closest_match_score'].idxmin()
            title_text = 'biggest difference'
            similarity_column = 'cluster_min_similarity'     
        else:
            target_row_index = cluster_df['closest_match_score'].idxmax()
            title_text = 'closest match'
            similarity_column = 'cluster_max_similarity'
        
        # extract the required values for that row
        
        target_values = df.loc[target_row_index].to_dict()
        
        target_id = target_values['item_id']
        compare_id = target_values['closest_match_id']
        cluster_size = target_values['cluster_size']
        cluster_avg = str(target_values['cluster_avg_similarity'] * 100)[:4]
        comparison_stat = str(target_values[similarity_column] * 100)[:4]
        
        # pull the text to compare against (where item_id matches the target_id)
        comp_text = df.loc[df['item_id'] == compare_id, 'text'].values[0]

        res = view_diff(
            text_1 = target_values['text'],
            text_2 = comp_text,
            label_1 = target_id,
            label_2 = compare_id,
            title = title or (
                f"Cluster_id: {cluster_id}, size: {cluster_size} (avg {cluster_avg}% similarity). "
                f"<br>Showing {title_text} within cluster ({comparison_stat}% similar)"                
            ).strip()
        )

        return res


    def diff_by_line(self, line = 0, title = None):
        df = self.df
        cluster_id = df.at[line, 'cluster_id']
        res = self.diff_by_cluster_id(cluster_id = cluster_id, title = title)
        return res


class CrossGroupMatches:
    """Wrapper for cross-group match analysis results."""

    def __init__(self, df, original_df=None, identifier_column=None, text_column=None, grouping_column=None):
        """
        Args:
            df: DataFrame with cross-group match results
            original_df: Original source DataFrame
            identifier_column: Column name for identifiers
            text_column: Column name for text
            grouping_column: Column name for grouping
        """
        self._df = df
        self._original_df = original_df
        self._identifier_column = identifier_column
        self._text_column = text_column
        self._grouping_column = grouping_column

    @property
    def df(self):
        """Access to the underlying DataFrame."""
        return self._df

    @property
    def empty(self):
        """Check if the result is empty."""
        return self._df.empty

    def __len__(self):
        """Return the number of rows."""
        return len(self._df)

    def __getitem__(self, key):
        """Allow DataFrame-like indexing."""
        return self._df[key]

    def __repr__(self):
        """Return string representation showing the underlying DataFrame."""
        return repr(self._df)

    def __str__(self):
        """Return string representation showing the underlying DataFrame."""
        return str(self._df)
    

    def describe(self):
        """
        Get summary statistics for cross-group match results.

        Returns:
            Dict containing statistics about the cross-group matches
        """
        if self._df.empty:
            return {
                'num_source_items': 0,
                'total_matches': 0,
                'avg_matches_per_item': 0.0,
                'avg_similarity': 0.0,
                'min_similarity': 0.0,
                'max_similarity': 0.0,
                'grouping_column': self._grouping_column,
                'identifier_column': self._identifier_column,
                'text_column': self._text_column
            }

        # Calculate matches per source item
        matches_per_item = self._df.groupby('source_id').size()

        return {
            'num_source_items': self._df['source_id'].nunique(),
            'total_matches': len(self._df),
            'avg_matches_per_item': matches_per_item.mean(),
            'avg_similarity': self._df['similarity'].mean(),
            'min_similarity': self._df['similarity'].min(),
            'max_similarity': self._df['similarity'].max(),
            'grouping_column': self._grouping_column,
            'identifier_column': self._identifier_column,
            'text_column': self._text_column
        }
    
    def diff(self, line = 0, title = None):
        """
        'source_id': source_id,
        'source_group': source_group,
        'match_id': match_id,
        'match_group': match['match_group'],
        'similarity': match['similarity'],
        'match_rank': rank,
        'source_text': source_text,
        'match_text': match['match_text']
        """
        df = self.df
        target_id = df['source_id'][line]
        compare_id = df['match_id'][line]
        similarity = str(df['similarity'][line] * 100)[:4]

        target_text = df['source_text'][line]
        compare_text = df['match_text'][line]

        if (similarity == '100.' and target_text != compare_text):
            similarity = '99.9'

        res = view_diff(
            text_1 = target_text,
            text_2 = compare_text,
            label_1 = target_id,
            label_2 = compare_id,
            title = title or f"Row: {line}. '{target_id}' is most closely related to '{compare_id}' ({similarity}%)"
        )

        return res
    
    def diff_by_id(self, id, title = None):
        df = self.df
        line = df.index[df['source_id'] == id][0]
        res = self.diff(line = line, title = title)
        return res


def normalize_text(text, normalize_case=True, normalize_whitespace=True, normalize_linebreaks=True):
    """
    Normalize text for better similarity matching.

    Args:
        text: Input text string
        normalize_case: Convert to lowercase
        normalize_whitespace: Strip and collapse whitespace
        normalize_linebreaks: Normalize line breaks to single newline

    Returns:
        Normalized text string
    """
    if normalize_case:
        text = text.lower()

    if normalize_linebreaks:
        # Normalize all line break styles to \n
        text = text.replace('\r\n', '\n').replace('\r', '\n')
        # Collapse multiple consecutive line breaks to single line break
        text = re.sub(r'\n\s*\n+', '\n\n', text)

    if normalize_whitespace:
        # Strip leading/trailing whitespace from each line
        lines = text.split('\n')
        lines = [line.strip() for line in lines]
        text = '\n'.join(lines)
        # Collapse multiple spaces to single space
        text = re.sub(r'[ \t]+', ' ', text)
        # Remove trailing/leading whitespace from entire text
        text = text.strip()

    return text


def vectorize_text(texts, max_features=None, ngram_range=(1, 3), token_pattern=DEFAULT_TOKEN_PATTERN):
    """
    Vectorize text using TF-IDF.

    Args:
        texts: List of text strings
        max_features: Maximum number of features (None = unlimited)
        ngram_range: Tuple of (min_n, max_n) for n-grams
        token_pattern: Regex defining what counts as a token. Use at most one
            capture group (sklearn keeps only the first); prefer (?:...) for grouping.

    Returns:
        Tuple of (vectors, vectorizer)
    """
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        token_pattern=token_pattern,
        lowercase=True,
        strip_accents='unicode'
    )
    vectors = vectorizer.fit_transform(texts)
    return vectors, vectorizer


def find_similar_pairs(prepared, threshold=0.8):
    """
    Find similar pairs of texts based on cosine similarity.

    Args:
        prepared: PreparedData instance (must be vectorized)
        threshold: Minimum similarity score

    Returns:
        SimilarPairs instance containing results and methods for export/display
    """
    prepared._validate_vectorized()

    vectors = prepared.vectors
    indices = prepared.unique_indices
    texts = prepared.unique_texts
    df = prepared.df
    identifier_column = prepared.identifier_column
    text_column = prepared.text_column

    similarity_matrix = cosine_similarity(vectors)
    similar_pairs = []

    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            similarity = similarity_matrix[i, j]
            if similarity >= threshold:
                # Use identifier value if available, otherwise use numeric index
                id_1 = df.loc[indices[i], identifier_column] if (df is not None and identifier_column and identifier_column in df.columns and indices[i] in df.index) else indices[i]
                id_2 = df.loc[indices[j], identifier_column] if (df is not None and identifier_column and identifier_column in df.columns and indices[j] in df.index) else indices[j]

                row = {
                    'id_1': id_1,
                    'id_2': id_2,
                    'similarity': similarity,
                    'text_1': texts[i],
                    'text_2': texts[j]
                }

                similar_pairs.append(row)

    result_df = pd.DataFrame(similar_pairs)
    if not result_df.empty:
        result_df = result_df.sort_values('similarity', ascending=False).reset_index(drop=True)

    return SimilarPairs(result_df, original_df=df, identifier_column=identifier_column, text_column=text_column)


def find_clusters(prepared, threshold=0.9):
    """
    Group texts into clusters based on similarity threshold.

    Args:
        prepared: PreparedData instance (must be vectorized)
        threshold: Similarity threshold for clustering

    Returns:
        Clusters instance containing results and methods for export/display
    """
    prepared._validate_vectorized()

    vectors = prepared.vectors
    indices = prepared.unique_indices
    texts = prepared.unique_texts
    df = prepared.df
    identifier_column = prepared.identifier_column
    text_column = prepared.text_column

    members = prepared.unique_members
    similarity_matrix = cosine_similarity(vectors)
    n = len(texts)

    assigned = set()
    cluster_id = 0
    rows = []

    for i in range(n):
        if i in assigned:
            continue

        cluster_id += 1
        cluster = [i]
        assigned.add(i)

        for j in range(i + 1, n):
            if j not in assigned and similarity_matrix[i, j] >= threshold:
                cluster.append(j)
                assigned.add(j)

        # Calculate cluster statistics
        cluster_similarities = []
        for idx1 in cluster:
            for idx2 in cluster:
                if idx1 < idx2:
                    cluster_similarities.append(similarity_matrix[idx1, idx2])

        cluster_size = len(cluster)
        avg_similarity = np.mean(cluster_similarities) if cluster_similarities else 1.0
        min_similarity = np.min(cluster_similarities) if cluster_similarities else 1.0
        max_similarity = np.max(cluster_similarities) if cluster_similarities else 1.0

        # Create a row for each item in the cluster
        for idx in cluster:
            # Find closest match for this item
            closest_match_index = None
            match_score = None

            if len(cluster) > 1:
                max_sim = -1
                for other_idx in cluster:
                    if idx != other_idx:
                        sim = similarity_matrix[idx, other_idx]
                        if sim > max_sim:
                            max_sim = sim
                            closest_match_index = indices[other_idx]
                            match_score = sim

            # Get identifier for this item (use identifier value if available, otherwise use numeric index)
            item_id = df.loc[indices[idx], identifier_column] if (df is not None and identifier_column and identifier_column in df.columns and indices[idx] in df.index) else indices[idx]

            # Get identifier for closest match (only if cluster has multiple items)
            closest_match_id = None
            if closest_match_index is not None:
                closest_match_id = df.loc[closest_match_index, identifier_column] if (df is not None and identifier_column and identifier_column in df.columns and closest_match_index in df.index) else closest_match_index

            row = {
                'cluster_id': cluster_id,
                'cluster_size': cluster_size,
                'item_id': item_id,
                'text': texts[idx],
                'closest_match_id': closest_match_id,
                'closest_match_score': match_score,
                'cluster_avg_similarity': avg_similarity,
                'cluster_min_similarity': min_similarity,
                'cluster_max_similarity': max_similarity,
                'source_rows': members[idx]
            }

            rows.append(row)

    result_df = pd.DataFrame(rows)
    if not result_df.empty:
        # Sort by cluster size (descending), then by cluster_id
        result_df = result_df.sort_values(['cluster_size', 'cluster_id'], ascending=[False, True]).reset_index(drop=True)

    return Clusters(result_df, original_df=df, identifier_column=identifier_column, text_column=text_column)


def find_cross_group_matches(prepared, grouping_column, source_group,
                            match_group=None, similarity_threshold=0.0, top_n_per_item=None):
    """
    Find the top N closest matches for each item from items in different groups.

    Args:
        prepared: PreparedData instance (must be vectorized)
        grouping_column: Column name to group by (REQUIRED)
        source_group: Specific group value to use as source (REQUIRED)
        match_group: Specific group value to use as matches (optional, None = any different group)
        similarity_threshold: Minimum similarity score to include
        top_n_per_item: Number of top matches to keep per source item (None = all matches)

    Returns:
        CrossGroupMatches instance containing results and methods for export/display
    """
    prepared._validate_vectorized()

    df = prepared.df
    vectors = prepared.vectors
    indices = prepared.unique_indices
    texts = prepared.unique_texts
    identifier_column = prepared.identifier_column
    text_column = prepared.text_column

    if source_group is None:
        raise ValueError("source_group is required")

    # Separate into source and match dataframes
    df_source = df[df[grouping_column] == source_group].copy()

    if match_group is not None:
        df_match = df[df[grouping_column] == match_group].copy()
    else:
        df_match = df[df[grouping_column] != source_group].copy()

    # Get indices for source and match groups
    source_indices = [i for i, idx in enumerate(indices) if idx in df_source.index]
    match_indices = [i for i, idx in enumerate(indices) if idx in df_match.index]

    if not source_indices or not match_indices:
        return CrossGroupMatches(pd.DataFrame(), original_df=df, identifier_column=identifier_column,
                                text_column=text_column, grouping_column=grouping_column)

    # Compute similarity only between source and match vectors
    source_vectors = vectors[source_indices]
    match_vectors = vectors[match_indices]
    similarity_matrix = cosine_similarity(source_vectors, match_vectors)

    # Collect all matches
    rows = []

    for i, source_idx in enumerate(source_indices):
        orig_idx = indices[source_idx]
        source_text = texts[source_idx]
        source_identifier = df.loc[orig_idx, identifier_column] if identifier_column and identifier_column in df.columns else None

        # Find all matches for this source item
        matches = []
        for j, match_idx in enumerate(match_indices):
            score = similarity_matrix[i, j]

            if score >= similarity_threshold:
                match_orig_idx = indices[match_idx]
                match_text = texts[match_idx]
                match_grp = df.loc[match_orig_idx, grouping_column]
                match_identifier = df.loc[match_orig_idx, identifier_column] if identifier_column and identifier_column in df.columns else None

                matches.append({
                    'match_index': match_orig_idx,
                    'match_identifier': match_identifier,
                    'match_text': match_text,
                    'match_group': match_grp,
                    'similarity': score
                })

        # Sort and limit matches
        matches = sorted(matches, key=lambda x: x['similarity'], reverse=True)
        if top_n_per_item is not None:
            matches = matches[:top_n_per_item]

        # Create rows
        for rank, match in enumerate(matches, 1):
            # Use identifier value if available, otherwise use numeric index
            source_id = source_identifier if source_identifier is not None else orig_idx
            match_id = match['match_identifier'] if match['match_identifier'] is not None else match['match_index']

            row = {
                'source_id': source_id,
                'source_group': source_group,
                'match_id': match_id,
                'match_group': match['match_group'],
                'similarity': match['similarity'],
                'match_rank': rank,
                'source_text': source_text,
                'match_text': match['match_text']
            }

            rows.append(row)

    result_df = pd.DataFrame(rows)

    if not result_df.empty:
        result_df = result_df.sort_values(
            ['similarity', 'source_id', 'match_rank'],
            ascending=[False, True, True]
        ).reset_index(drop=True)

    return CrossGroupMatches(result_df, original_df=df, identifier_column=identifier_column,
                            text_column=text_column, grouping_column=grouping_column)


def apply_filters(df, filters):
    """
    Apply filters to dataframe and return filtered dataframe and active filters list.

    Args:
        df: DataFrame to filter
        filters: Dict of {column: filter_value}

    Returns:
        Tuple of (filtered_df, active_filters)
    """
    filtered_df = df.copy()
    active_filters = []

    if filters:
        for col, filter_val in filters.items():
            if filter_val and col in filtered_df.columns:
                filtered_df = filtered_df[
                    filtered_df[col].astype(str).str.contains(
                        filter_val, case=False, na=False
                    )
                ]
                active_filters.append(f"{col}: '{filter_val}'")

    return filtered_df, active_filters


def prepare_data(df, text_column, identifier_column=None,
                 normalize_case=True, normalize_whitespace=True, normalize_linebreaks=True):
    """
    Prepare data for analysis: extract text, normalize, and deduplicate.

    Args:
        df: Input DataFrame
        text_column: Column name containing text to analyze
        identifier_column: Column name for identifiers (optional)
        normalize_case: Convert to lowercase
        normalize_whitespace: Strip and collapse whitespace
        normalize_linebreaks: Normalize line breaks

    Returns:
        PreparedData instance containing prepared data
    """
    # Validate that required columns exist
    if text_column not in df.columns:
        raise ValueError(
            f"Text column '{text_column}' not found in DataFrame. "
            f"Available columns: {list(df.columns)}"
        )

    if identifier_column is not None and identifier_column not in df.columns:
        raise ValueError(
            f"Identifier column '{identifier_column}' not found in DataFrame. "
            f"Available columns: {list(df.columns)}"
        )

    # Extract text column
    text_data = df[text_column].dropna().astype(str)
    original_indices = text_data.index.tolist()
    texts = text_data.tolist()

    # Apply normalization to all texts
    normalized_texts = []
    original_texts = []  # Keep original for display
    for text in texts:
        original_texts.append(text)
        normalized = normalize_text(
            text,
            normalize_case=normalize_case,
            normalize_whitespace=normalize_whitespace,
            normalize_linebreaks=normalize_linebreaks
        )
        normalized_texts.append(normalized)

    # Get unique NORMALIZED texts (preserve order and track original indices)
    # Use normalized text for deduplication but keep original for display
    seen = {}
    unique_texts = []
    unique_original_texts = []
    unique_indices = []
    unique_members = []  # every row index that collapsed into each unique text
    for idx, norm_text, orig_text in zip(original_indices, normalized_texts, original_texts):
        if norm_text not in seen:
            seen[norm_text] = len(unique_texts)
            unique_texts.append(norm_text)
            unique_original_texts.append(orig_text)
            unique_indices.append(idx)
            unique_members.append([idx])
        else:
            unique_members[seen[norm_text]].append(idx)

    return PreparedData(
        df=df,
        text_column=text_column,
        identifier_column=identifier_column,
        unique_texts=unique_texts,
        unique_original_texts=unique_original_texts,
        unique_indices=unique_indices,
        original_count=len(texts),
        unique_members=unique_members
    )



def analyze_similarity(df, text_column, similarity_threshold=0.8, cluster_threshold=0.9,
                      normalize_case=True, normalize_whitespace=True, normalize_linebreaks=True,
                      max_features=None, ngram_range=(1, 3), token_pattern=DEFAULT_TOKEN_PATTERN):
    """
    Main analysis function that performs complete similarity analysis.

    Args:
        df: Input DataFrame
        text_column: Column containing text to analyze
        similarity_threshold: Minimum similarity for pairs
        cluster_threshold: Minimum similarity for clustering
        normalize_case: Convert to lowercase
        normalize_whitespace: Strip and collapse whitespace
        normalize_linebreaks: Normalize line breaks
        max_features: Maximum TF-IDF features (None = unlimited)
        ngram_range: Tuple of (min_n, max_n) for n-grams
        token_pattern: Regex defining what counts as a token

    Returns:
        Dict containing:
            - unique_texts: List of unique normalized texts
            - unique_indices: List of original indices
            - vectors: TF-IDF vectors
            - vectorizer: Fitted vectorizer
            - similarity_matrix: Similarity matrix
            - similar_pairs: List of similar pairs
            - clusters: List of clusters
            - stats: Dict of statistics
    """
    # Prepare and vectorize
    prepared = prepare_data(
        df, text_column,
        normalize_case=normalize_case,
        normalize_whitespace=normalize_whitespace,
        normalize_linebreaks=normalize_linebreaks
    ).vectorize(max_features=max_features, ngram_range=ngram_range, token_pattern=token_pattern)

    unique_texts = prepared.unique_texts
    unique_original_texts = prepared.unique_original_texts
    unique_indices = prepared.unique_indices
    original_count = prepared.original_count
    vectors, vectorizer = prepared.vectors, prepared.vectorizer

    similarity_matrix = cosine_similarity(vectors)
    similar_pairs = find_similar_pairs(prepared, threshold=similarity_threshold)
    clusters = find_clusters(prepared, threshold=cluster_threshold)

    # Calculate statistics from the cluster DataFrame
    clusters_df = clusters.df if not clusters.df.empty else pd.DataFrame()
    if not clusters_df.empty:
        cluster_sizes = clusters_df.groupby('cluster_id')['cluster_size'].first()
        num_clusters = len(cluster_sizes)
        avg_cluster_size = cluster_sizes.mean()
        max_cluster_size = cluster_sizes.max()
    else:
        num_clusters = 0
        avg_cluster_size = 0
        max_cluster_size = 0

    stats = {
        'total_items': original_count,
        'unique_items': len(unique_texts),
        'duplicate_items': original_count - len(unique_texts),
        'similar_pairs': len(similar_pairs.df),
        'num_clusters': num_clusters,
        'avg_cluster_size': avg_cluster_size,
        'max_cluster_size': max_cluster_size
    }

    return {
        'unique_texts': unique_texts,
        'unique_original_texts': unique_original_texts,
        'unique_indices': unique_indices,
        'vectors': vectors,
        'vectorizer': vectorizer,
        'similarity_matrix': similarity_matrix,
        'similar_pairs': similar_pairs,
        'clusters': clusters,
        'stats': stats
    }
