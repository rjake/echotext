#!/usr/bin/env python3
"""
Streamlit app for vectorizing CSV column values and identifying similar ones.
"""

import streamlit as st
import pandas as pd
import numpy as np
import math
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import plotly.express as px
import plotly.graph_objects as go
import difflib


# Page configuration
st.set_page_config(
    page_title="CSV Similarity Analyzer",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for text wrapping
st.markdown("""
<style>
    /* Wrap text in code blocks */
    .stCodeBlock {
        white-space: pre-wrap !important;
        word-wrap: break-word !important;
        overflow-wrap: break-word !important;
    }

    /* Wrap text in text areas */
    .stTextArea textarea {
        white-space: pre-wrap !important;
        word-wrap: break-word !important;
        overflow-wrap: break-word !important;
    }

    /* Wrap text in dataframes */
    .dataframe td {
        white-space: pre-wrap !important;
        word-wrap: break-word !important;
        max-width: 500px !important;
    }

    .stExpander code {
        background-color: transparent !important;
        color: inherit !important;
        border: none !important;
        padding: 0 !important;
        font-family: monospace !important;
    }
    /* Better code block styling */
    code {
        white-space: pre-wrap !important;
        word-wrap: break-word !important;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_diff_css():
    """Load CSS for diff display once and cache it."""
    try:
        with open('./style.css') as f:
            return f.read()
    except FileNotFoundError:
        # Fallback CSS if file doesn't exist on Posit Connect
        return ""


@st.cache_data
def compute_similarity_matrix(_vectors):
    """
    Compute cosine similarity matrix and cache it.

    Args:
        _vectors: Sparse matrix of TF-IDF vectors (prefixed with _ to avoid hashing)

    Returns:
        Similarity matrix as numpy array
    """
    return cosine_similarity(_vectors)


def format_percentage(value):
    """
    Format a decimal similarity score as a percentage, rounding down to 0.1%.

    Args:
        value: Decimal value (e.g., 0.991)

    Returns:
        Formatted percentage string (e.g., "99.1%")
    """
    return f"{math.floor(value * 1000) / 10:.1f}%"


def detect_sql(text):
    """
    Simple heuristic to detect if text might be SQL.

    Args:
        text: Text to check

    Returns:
        True if text appears to be SQL, False otherwise
    """
    sql_keywords = ['select', 'from', 'where', 'insert', 'update', 'delete', 'create', 'alter', 'drop', 'join', 'group by', 'order by']
    text_lower = text.lower()
    # Check if text contains at least 2 SQL keywords
    keyword_count = sum(1 for keyword in sql_keywords if keyword in text_lower)
    return keyword_count >= 2


def display_text(text, key=None, height=None):
    """
    Display text with appropriate formatting and syntax highlighting.
    Auto-detects SQL and applies syntax highlighting accordingly.

    Args:
        text: Text to display
        key: Unique key for widget (unused, kept for compatibility)
        height: Height in pixels for text area (unused, kept for compatibility)
    """
    # Auto-detect SQL and apply appropriate syntax highlighting
    if detect_sql(text):
        st.code(text, language='sql', line_numbers=True)
    else:
        st.code(text, language=None, line_numbers=True)


def display_text_preview(text, max_length=300):
    """
    Display a preview of text with appropriate formatting and syntax highlighting.
    Auto-detects SQL and applies syntax highlighting accordingly.

    Args:
        text: Text to display
        max_length: Maximum length before truncating (unused, kept for compatibility)
    """
    # Auto-detect SQL and apply appropriate syntax highlighting
    if detect_sql(text):
        st.code(text, language='sql', line_numbers=True)
    else:
        st.code(text, language=None, line_numbers=True)


def display_item_comparison(df, results, index_1, text_1, label_1, index_2, text_2, label_2, key_prefix):
    """
    Display a standardized comparison between two items.
    Order: dataframe → diff → display_text (in containers)

    Args:
        df: DataFrame with the data
        results: Results dict from session state
        index_1: Index of first item
        text_1: Text content of first item
        label_1: Label for first item (e.g., "Item 1")
        index_2: Index of second item
        text_2: Text content of second item
        label_2: Label for second item (e.g., "Item 2")
        key_prefix: Unique prefix for widget keys
    """
    # 1. Show dataframes side-by-side
    col1, col2 = st.columns(2)

    with col1:
        st.markdown(f"**{label_1}:**")
        if results['display_columns']:
            try:
                row1 = df.loc[index_1, results['display_columns']]
                st.dataframe(row1.to_frame().T, use_container_width=True)
            except (KeyError, IndexError):
                st.caption(f"Index {index_1} not found in DataFrame")

    with col2:
        st.markdown(f"**{label_2}:**")
        if results['display_columns']:
            try:
                row2 = df.loc[index_2, results['display_columns']]
                st.dataframe(row2.to_frame().T, use_container_width=True)
            except (KeyError, IndexError):
                st.caption(f"Index {index_2} not found in DataFrame")

    # 2. Show diff view
    #with st.expander("📋 Show Diff", expanded=False):
    differ = difflib.HtmlDiff(wrapcolumn=80)
    lines1 = text_1.splitlines()
    lines2 = text_2.splitlines()

    # Get diff context setting directly from session state (default to False for minimal context)
    # Note: difflib's context parameter is inverted - context=False shows full text, context=True shows minimal
    show_full_text = st.session_state.get('diff_show_context', False)

    diff_html = differ.make_table(
        lines1,
        lines2,
        fromdesc=f"{label_1} (Index {index_1})",
        todesc=f"{label_2} (Index {index_2})",
        context=not show_full_text,  # Invert: checkbox checked = full text = context False
        numlines=2
    )

    # Read CSS and inject into iframe (cached)
    diff_css = load_diff_css()

    # Calculate dynamic height based on number of lines
    max_lines = max(len(lines1), len(lines2))
    dynamic_height = min(max(300, max_lines * 20 + 100), 500)

    # Wrap in container with height constraints
    full_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <style>
            {diff_css}
            body {{
                margin: 0;
                padding: 0;
                overflow: auto;
            }}
        </style>
    </head>
    <body>
        {diff_html}
    </body>
    </html>
    """
    st.components.v1.html(full_html, height=dynamic_height, scrolling=True)

    # 3. Show code blocks in containers
    # st.divider()
    # with st.container(height=400):
    #     col1, col2 = st.columns(2)

    #     with col1:
    #         st.markdown(f"**{label_1}:**")
    #         display_text(text_1, key=f"{key_prefix}_text1")

    #     with col2:
    #         st.markdown(f"**{label_2}:**")
    #         display_text(text_2, key=f"{key_prefix}_text2")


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
    import re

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


def vectorize_text(texts, max_features=None, ngram_range=(1, 3)):
    """Vectorize text using TF-IDF."""
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        lowercase=True,
        strip_accents='unicode'
    )
    vectors = vectorizer.fit_transform(texts)
    return vectors, vectorizer


def find_similar_pairs(vectors, indices, texts, threshold=0.8):
    """Find similar pairs of texts based on cosine similarity."""
    similarity_matrix = compute_similarity_matrix(vectors)
    similar_pairs = []

    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            similarity = similarity_matrix[i, j]
            if similarity >= threshold:
                similar_pairs.append({
                    'index_1': indices[i],
                    'index_2': indices[j],
                    'similarity': similarity,
                    'text_1': texts[i],
                    'text_2': texts[j]
                })

    return sorted(similar_pairs, key=lambda x: x['similarity'], reverse=True)


def find_clusters(vectors, indices, texts, threshold=0.9):
    """Group texts into clusters based on similarity threshold."""
    similarity_matrix = compute_similarity_matrix(vectors)
    n = len(texts)

    assigned = set()
    clusters = []

    for i in range(n):
        if i in assigned:
            continue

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

        # Calculate pairwise similarities within cluster
        pairwise_sims = []
        for idx in cluster:
            item_sims = {
                'index': indices[idx],
                'text': texts[idx],
                'similarities': {}
            }
            for other_idx in cluster:
                if idx != other_idx:
                    item_sims['similarities'][indices[other_idx]] = similarity_matrix[idx, other_idx]

            # Find closest match for this item
            if item_sims['similarities']:
                closest_idx = max(item_sims['similarities'].items(), key=lambda x: x[1])
                item_sims['closest_match'] = closest_idx[0]
                item_sims['match_score'] = closest_idx[1]
            else:
                item_sims['closest_match'] = None
                item_sims['match_score'] = None

            pairwise_sims.append(item_sims)

        clusters.append({
            'cluster_id': len(clusters) + 1,
            'size': len(cluster),
            'indices': [indices[idx] for idx in cluster],
            'texts': [texts[idx] for idx in cluster],
            'avg_similarity': np.mean(cluster_similarities) if cluster_similarities else 1.0,
            'min_similarity': np.min(cluster_similarities) if cluster_similarities else 1.0,
            'max_similarity': np.max(cluster_similarities) if cluster_similarities else 1.0,
            'pairwise_similarities': pairwise_sims
        })

    return sorted(clusters, key=lambda x: x['size'], reverse=True)


def create_cluster_size_chart(clusters):
    """Create a bar chart of cluster sizes."""
    cluster_data = pd.DataFrame([
        {'Cluster ID': c['cluster_id'], 'Size': c['size']}
        for c in clusters[:20]  # Top 20 clusters
    ])

    fig = px.bar(
        cluster_data,
        x='Cluster ID',
        y='Size',
        title='Cluster Sizes (Top 20)',
        labels={'Size': 'Number of Items'},
        color='Size',
        color_continuous_scale='Viridis'
    )

    return fig


def create_similarity_distribution(similar_pairs):
    """Create a histogram of similarity scores."""
    if not similar_pairs:
        return None

    similarities = [pair['similarity'] for pair in similar_pairs]

    fig = px.histogram(
        x=similarities,
        nbins=50,
        title='Distribution of Similarity Scores',
        labels={'x': 'Similarity Score', 'y': 'Count'},
        color_discrete_sequence=['#636EFA']
    )

    fig.update_layout(
        xaxis_title='Similarity Score',
        yaxis_title='Count',
        showlegend=False
    )

    return fig


def apply_filters(df, filters):
    """Apply filters to dataframe and return filtered dataframe and active filters list."""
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


def filter_pairs_by_indices(pairs, valid_indices):
    """Filter pairs to only include those where both indices are in valid_indices."""
    return [
        pair for pair in pairs
        if pair['index_1'] in valid_indices and pair['index_2'] in valid_indices
    ]


def filter_clusters_by_indices(clusters, valid_indices):
    """Filter clusters to only include items with indices in valid_indices."""
    filtered_clusters = []
    for cluster in clusters:
        filtered_indices = [idx for idx in cluster['indices'] if idx in valid_indices]
        if filtered_indices:
            filtered_texts = [cluster['texts'][i] for i, idx in enumerate(cluster['indices']) if idx in valid_indices]

            # Filter pairwise similarities to only include valid indices
            filtered_pairwise = []
            for item in cluster['pairwise_similarities']:
                if item['index'] in valid_indices:
                    filtered_sims = {k: v for k, v in item['similarities'].items() if k in valid_indices}

                    # Recalculate closest match among valid indices
                    closest_match = None
                    match_score = None
                    if filtered_sims:
                        closest_idx = max(filtered_sims.items(), key=lambda x: x[1])
                        closest_match = closest_idx[0]
                        match_score = closest_idx[1]

                    filtered_pairwise.append({
                        'index': item['index'],
                        'text': item['text'],
                        'similarities': filtered_sims,
                        'closest_match': closest_match,
                        'match_score': match_score
                    })

            # Recalculate cluster statistics for filtered items
            cluster_similarities = []
            for item in filtered_pairwise:
                cluster_similarities.extend(item['similarities'].values())

            filtered_clusters.append({
                'cluster_id': cluster['cluster_id'],
                'size': len(filtered_indices),
                'indices': filtered_indices,
                'texts': filtered_texts,
                'avg_similarity': np.mean(cluster_similarities) if cluster_similarities else 1.0,
                'min_similarity': np.min(cluster_similarities) if cluster_similarities else 1.0,
                'max_similarity': np.max(cluster_similarities) if cluster_similarities else 1.0,
                'pairwise_similarities': filtered_pairwise
            })
    return sorted(filtered_clusters, key=lambda x: x['size'], reverse=True)


def find_cross_group_matches(df, vectors, indices, texts, grouping_column, similarity_threshold=0.0, source_group_filter=None, match_group_filter=None):
    """
    Find the best match for each item from items in different groups.
    Groups results by source item, showing the single best match per source.

    Args:
        df: Original dataframe
        vectors: TF-IDF vectors
        indices: Original row indices
        texts: Text values
        grouping_column: Column name to group by
        similarity_threshold: Minimum similarity score to include
        source_group_filter: If provided, only include items from this source group
        match_group_filter: If provided, only include matches from this match group

    Returns:
        List of dicts, each containing a source item and its best match:
        {
            'source_index': int,
            'source_text': str,
            'source_group': str,
            'best_match': {
                'match_index': int,
                'match_text': str,
                'match_group': str,
                'similarity': float
            } or None
        }
    """
    similarity_matrix = compute_similarity_matrix(vectors)

    # Build mapping from index to group value
    index_to_group = {}
    for idx in indices:
        if idx in df.index and grouping_column in df.columns:
            index_to_group[idx] = df.loc[idx, grouping_column]

    # Build matches for each source item
    source_items = {}

    for i, idx1 in enumerate(indices):
        group1 = index_to_group.get(idx1)
        if group1 is None:
            continue

        # Skip if source group filter is specified and this item doesn't match
        if source_group_filter is not None and str(group1) != str(source_group_filter):
            continue

        # Initialize this source item if not seen
        if idx1 not in source_items:
            source_items[idx1] = {
                'source_index': idx1,
                'source_text': texts[i],
                'source_group': group1,
                'matches': []
            }

        # Find all cross-group matches for this item
        for j, idx2 in enumerate(indices):
            if i == j:  # Skip self-comparison
                continue

            group2 = index_to_group.get(idx2)
            if group2 is None or group1 == group2:
                continue

            # Skip if match group filter is specified and this item doesn't match
            if match_group_filter is not None and str(group2) != str(match_group_filter):
                continue

            # This is a cross-group comparison
            score = similarity_matrix[i, j]

            if score >= similarity_threshold:
                source_items[idx1]['matches'].append({
                    'match_index': idx2,
                    'match_text': texts[j],
                    'match_group': group2,
                    'similarity': score
                })

    # Keep only the best match for each source item
    for source_idx in source_items:
        matches = source_items[source_idx]['matches']
        if matches:
            # Sort by similarity and keep only the best
            best = max(matches, key=lambda x: x['similarity'])
            source_items[source_idx]['best_match'] = best
        else:
            source_items[source_idx]['best_match'] = None
        # Remove the matches list
        del source_items[source_idx]['matches']

    # Convert to list and filter out items with no matches
    results = [item for item in source_items.values() if item['best_match'] is not None]

    # Sort by best match similarity
    results = sorted(results, key=lambda x: x['best_match']['similarity'], reverse=True)

    return results


def main():
    # Load CSS (cached)
    css = load_diff_css()

    if css:  # Only apply if CSS file exists
        st.markdown(f'<style>{css}</style>', unsafe_allow_html=True)

    st.title("🔍 CSV Similarity Analyzer")
    st.markdown("""
    Upload a CSV file, select a column to analyze, and discover similar text entries using TF-IDF vectorization
    and cosine similarity.
    """)

    # Sidebar configuration
    with st.sidebar:
        st.header("⚙️ Configuration")

        # File upload
        uploaded_file = st.file_uploader(
            "Upload CSV file",
            type=['csv'],
            help="Upload a CSV file to analyze"
        )

        if uploaded_file is not None:
            # Load data
            try:
                df = pd.read_csv(uploaded_file)
                st.success(f"Loaded {len(df)} rows with {len(df.columns)} columns")

                # Store in session state
                st.session_state['df'] = df
                st.session_state['uploaded'] = True

            except Exception as e:
                st.error(f"Error loading CSV: {e}")
                return

        if 'uploaded' in st.session_state and st.session_state['uploaded']:
            df = st.session_state['df']

            st.divider()

            # Column selection
            st.subheader("Column Selection")

            # Select identifier column
            identifier_column = st.selectbox(
                "Unique identifier column",
                options=df.columns.tolist(),
                help="Select the column that uniquely identifies each row"
            )

            # Select column to vectorize
            other_columns_for_text = [col for col in df.columns if col != identifier_column]
            text_column = st.selectbox(
                "Column to analyze",
                options=other_columns_for_text,
                help="Select the column containing text to analyze for similarity"
            )

            st.divider()

            # Text normalization settings
            st.subheader("Text Normalization")

            with st.expander("Normalization Options", expanded=False):
                st.markdown("""
                Normalize text before analysis to handle formatting variations:
                """)

                normalize_case = st.checkbox(
                    "Normalize case",
                    value=True,
                    help="Convert all text to lowercase (SELECT → select)"
                )

                normalize_whitespace = st.checkbox(
                    "Normalize whitespace",
                    value=True,
                    help="Strip leading/trailing spaces and collapse multiple spaces to single space"
                )

                normalize_linebreaks = st.checkbox(
                    "Normalize line breaks",
                    value=True,
                    help="Normalize line break styles and collapse multiple blank lines"
                )

                if normalize_case or normalize_whitespace or normalize_linebreaks:
                    st.info("✓ Text will be normalized before comparing for duplicates and similarity")
                else:
                    st.warning("⚠️ No normalization enabled - formatting variations may be treated as different")

            st.divider()

            # Similarity settings
            st.subheader("Similarity Settings")

            similarity_threshold = st.slider(
                "Similarity threshold (pairs)",
                min_value=0.0,
                max_value=1.0,
                value=0.7,
                step=0.05,
                help="Minimum similarity score to consider items as similar"
            )

            cluster_threshold = st.slider(
                "Cluster threshold",
                min_value=0.0,
                max_value=1.0,
                value=0.9,
                step=0.05,
                help="Similarity threshold for grouping items into clusters"
            )

            st.divider()

            # Advanced settings
            with st.expander("Advanced Settings"):
                ngram_min = st.number_input("N-gram min", min_value=1, max_value=5, value=1)
                ngram_max = st.number_input("N-gram max", min_value=1, max_value=5, value=3)
                max_features = st.number_input(
                    "Max features (0 = unlimited)",
                    min_value=0,
                    max_value=50000,
                    value=0,
                    step=1000,
                    help="Limit number of TF-IDF features for performance"
                )

            # Run analysis button
            st.divider()

            analyze_button = st.button("🚀 Analyze Similarity", type="primary", use_container_width=True)

            if analyze_button:
                with st.spinner("Analyzing similarity..."):
                    # Extract text column
                    text_data = df[text_column].dropna().astype(str)
                    original_indices = text_data.index.tolist()
                    texts = text_data.tolist()

                    if len(texts) < 2:
                        st.error("Need at least 2 rows to compare")
                        return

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
                    for idx, norm_text, orig_text in zip(original_indices, normalized_texts, original_texts):
                        if norm_text not in seen:
                            seen[norm_text] = len(unique_texts)
                            unique_texts.append(norm_text)
                            unique_original_texts.append(orig_text)
                            unique_indices.append(idx)

                    st.info(f"Found {len(unique_texts)} unique items out of {len(texts)} total (after normalization)")

                    # Vectorize
                    max_feat = max_features if max_features > 0 else None
                    vectors, vectorizer = vectorize_text(
                        unique_texts,
                        max_features=max_feat,
                        ngram_range=(ngram_min, ngram_max)
                    )

                    # Find similar pairs
                    similar_pairs = find_similar_pairs(
                        vectors,
                        unique_indices,
                        unique_texts,
                        threshold=similarity_threshold
                    )

                    # Find clusters
                    clusters = find_clusters(
                        vectors,
                        unique_indices,
                        unique_texts,
                        threshold=cluster_threshold
                    )

                    # Store results in session state
                    st.session_state['results'] = {
                        'similar_pairs': similar_pairs,
                        'clusters': clusters,
                        'vectors': vectors,
                        'vectorizer': vectorizer,
                        'text_column': text_column,
                        'identifier_column': identifier_column,
                        'unique_texts': unique_texts,
                        'unique_original_texts': unique_original_texts,
                        'unique_indices': unique_indices,
                        'similarity_matrix': compute_similarity_matrix(vectors),
                        'similarity_threshold': similarity_threshold,
                        'normalize_case': normalize_case,
                        'normalize_whitespace': normalize_whitespace,
                        'normalize_linebreaks': normalize_linebreaks
                    }

                    # Mark that we just completed analysis (to show banner)
                    st.session_state['analysis_just_completed'] = True

                    st.success("Analysis complete!")
                    st.rerun()

            # Display options - show after analysis is complete
            if 'results' in st.session_state:
                st.divider()
                st.subheader("Display Options")

                # Get columns from the analysis
                results = st.session_state['results']
                text_column = results['text_column']
                identifier_column = results['identifier_column']
                other_columns = [col for col in df.columns if col != text_column]

                # Initialize display_columns in session state if not exists
                if 'display_columns' not in st.session_state:
                    st.session_state['display_columns'] = [identifier_column] + [c for c in other_columns[:3] if c != identifier_column]

                display_columns = st.multiselect(
                    "Additional columns to display",
                    options=other_columns,
                    default=st.session_state['display_columns'],
                    help="Select columns to include in result details (affects display only, not analysis)",
                    key='display_columns_select'
                )

                # Update session state
                st.session_state['display_columns'] = display_columns

                # Also update in results for backward compatibility
                st.session_state['results']['display_columns'] = display_columns

                # Diff display options
                st.checkbox(
                    "Show full text in diff view",
                    value=False,
                    help="When enabled, shows all lines. When disabled, shows only changed lines with minimal context.",
                    key='diff_show_context'
                )

                st.divider()
                with st.expander("🔍 Filter Results (Clusters & Pairs Only)", expanded=False):
                    st.markdown("Filter results in **Analysis Overview** and **Clusters** tabs by searching in any column")
                    st.info("ℹ️ These filters do not affect the Cross-Group Matches tab")

                    # Initialize filters dict in session state if not exists
                    if 'filters' not in st.session_state:
                        st.session_state['filters'] = {}

                    # Create text input for each column
                    for col in df.columns:
                        filter_value = st.text_input(
                            f"Filter {col}",
                            value=st.session_state['filters'].get(col, ""),
                            key=f"filter_{col}",
                            placeholder=f"Search in {col}...",
                            help=f"Case-insensitive search in {col} column"
                        )
                        st.session_state['filters'][col] = filter_value

                    # Clear filters button
                    if any(st.session_state['filters'].values()):
                        if st.button("Clear All Filters", width='stretch'):
                            st.session_state['filters'] = {}
                            st.rerun()

    # Main content area - Always show tabs
    # If no results yet, only show Getting Started tab
    if 'results' not in st.session_state:
        tabs = st.tabs(["📖 Getting Started"])
        with tabs[0]:
            st.info("👈 Upload a CSV file and configure settings in the sidebar to get started")

            col1, col2 = st.columns([1, 1])

            with col1:
                st.markdown("""
                ### How to use:

                1. **Upload CSV**: Click the upload button in the sidebar
                2. **Select Column**: Choose which column to analyze for similarity
                3. **Configure Settings**: Adjust similarity thresholds and normalization options
                4. **Run Analysis**: Click the "Analyze Similarity" button
                5. **Explore Results**: View similar pairs, clusters, and visualizations

                ### Features:

                - 📊 Interactive visualizations
                - 🔍 Detailed similarity analysis using TF-IDF vectorization
                - 📥 Export results to CSV
                - 🎯 Customizable thresholds
                - 📈 Cluster analysis
                - 🔀 Cross-group comparison
                - 🔤 Text normalization (case, whitespace, line breaks)
                - 💾 Auto-detected syntax highlighting
                - 📄 Text wrapping for long content

                ### Use Cases:

                - **SQL Queries**: Find duplicate or similar query logic
                - **Product Descriptions**: Identify duplicate listings
                - **Code Snippets**: Detect similar code patterns
                - **Documentation**: Find redundant or similar content
                - **Error Messages**: Group similar error logs
                - **Any Text Data**: Compare any text-based content
                """)

            with col2:
                st.markdown("### 💡 SQL Example")
                st.markdown("""
                **Example:** Analyzing SQL expressions for duplicates
                """)

                example_query = """
select
    query_identifier,        
    sql_query,
    asset_name,
    source_path,
    asset_class,
    asset_id
from 
    sql_parser_query_metadata
where 
    asset_type = 'qlik sense'
"""

                st.code(example_query, language='sql')

                st.markdown("""
                **Perfect for SQL analysis:**
                - Finding duplicate logic across queries
                - Identifying similar CASE expressions
                - Standardizing indicator column definitions
                - Comparing queries from different sources

                **For other text types:** Simply upload any CSV with a text column to analyze!
                """)
        return

    # Display results
    results = st.session_state['results']
    df = st.session_state['df']

    # Apply filters to the dataframe (only affects Clusters and Analysis Overview tabs)
    filters = st.session_state.get('filters', {})
    filtered_df, active_filters = apply_filters(df, filters)

    # Filter pairs and clusters based on filtered dataframe indices
    valid_indices = set(filtered_df.index)
    filtered_pairs = filter_pairs_by_indices(results['similar_pairs'], valid_indices)
    filtered_clusters = filter_clusters_by_indices(results['clusters'], valid_indices)

    # Show banner if analysis just completed
    if st.session_state.get('analysis_just_completed', False):
        st.success("✅ Analysis complete! Click the **'📊 Analysis Overview'** tab to view your results.")
        # Clear the flag so it doesn't show on next interaction
        st.session_state['analysis_just_completed'] = False

    # Show total row count at the top
    if active_filters:
        st.info(f"📊 Showing **{len(filtered_df):,}** of **{len(df):,}** rows | Active filters: {', '.join(active_filters)}")
    else:
        st.info(f"📊 Total rows: **{len(filtered_df):,}**")

    # Create tabs for different views - always include Getting Started as first tab
    # Cross-Group Matches tab is always shown when results exist
    tabs = st.tabs([
        "📖 Getting Started",
        "📊 Analysis Overview",
        "🔗 Similar Pairs",
        "🎯 Clusters",
        "🔀 Cross-Group Matches",
        "📈 Visualizations"
    ])
    tab_help, tab1, tab2, tab3, tab_cross_group, tab_viz = tabs

    # Getting Started tab - always available
    with tab_help:
        col1, col2 = st.columns([1, 1])

        with col1:
            st.markdown("""
            ### How to use:

            1. **Upload CSV**: Click the upload button in the sidebar
            2. **Select Column**: Choose which column to analyze for similarity
            3. **Configure Settings**: Adjust similarity thresholds and normalization options
            4. **Run Analysis**: Click the "Analyze Similarity" button
            5. **Explore Results**: View similar pairs, clusters, and visualizations

            ### Features:

            - 📊 Interactive visualizations
            - 🔍 Detailed similarity analysis using TF-IDF vectorization
            - 📥 Export results to CSV
            - 🎯 Customizable thresholds
            - 📈 Cluster analysis
            - 🔀 Cross-group comparison
            - 🔤 Text normalization (case, whitespace, line breaks)
            - 💾 Auto-detected syntax highlighting
            - 📄 Text wrapping for long content

            ### Use Cases:

            - **SQL Queries**: Find duplicate or similar query logic
            - **Product Descriptions**: Identify duplicate listings
            - **Code Snippets**: Detect similar code patterns
            - **Documentation**: Find redundant or similar content
            - **Error Messages**: Group similar error logs
            - **Any Text Data**: Compare any text-based content
            """)

        with col2:
            st.markdown("### 💡 SQL Example")
            st.markdown("""
            **Example:** Analyzing SQL expressions for duplicates
            """)

            example_query = """select
    expression,

    -- source attributes
    source_location,
    source_schema,
    source_table,
    source_column,
    source_step,

    -- query attributes
    clause

from
    sql_parser_results
where
    lower(expression) like 'case %'
    and target_column like '%_ind'
order by expression
limit 10000"""

            st.code(example_query, language='sql')

            st.markdown("""
            **Perfect for SQL analysis:**
            - Finding duplicate logic across queries
            - Identifying similar CASE expressions
            - Standardizing indicator column definitions
            - Comparing queries from different sources

            **For other text types:** Simply upload any CSV with a text column to analyze!
            """)

    with tab1:
        st.header("Analysis Overview")

        # Show normalization settings if any are enabled
        normalizations_applied = []
        if results.get('normalize_case', False):
            normalizations_applied.append("case")
        if results.get('normalize_whitespace', False):
            normalizations_applied.append("whitespace")
        if results.get('normalize_linebreaks', False):
            normalizations_applied.append("line breaks")

        if normalizations_applied:
            st.info(f"📝 Text normalized: {', '.join(normalizations_applied)}")

        # Key metrics
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Total Items", len(results['unique_texts']))

        with col2:
            st.metric("Similar Pairs", len(filtered_pairs))

        with col3:
            # Only count clusters with 2+ items
            multi_item_clusters = [c for c in filtered_clusters if c['size'] >= 2]
            st.metric("Clusters of 2 or More", len(multi_item_clusters))

        with col4:
            # Only calculate average for clusters with 2+ items
            avg_cluster_size = np.mean([c['size'] for c in multi_item_clusters]) if multi_item_clusters else 0
            st.metric("Avg. Cluster Size", f"{avg_cluster_size:.1f}")

        st.divider() 

        # Top similar pairs preview
        if filtered_pairs:
            st.subheader("Top 5 Most Similar Pairs")
            for i, pair in enumerate(filtered_pairs[:5], 1):
                with st.expander(f"`Pair {i:<5} Similarity {format_percentage(pair['similarity'])}`"):
                    display_item_comparison(
                        df, results,
                        pair['index_1'], pair['text_1'], "Item 1",
                        pair['index_2'], pair['text_2'], "Item 2",
                        f"overview_pair_{i}"
                    )
            
        if filtered_clusters:
            st.subheader("Top 5 Largest Clusters")
            for cluster in filtered_clusters[:5]:
                cluster_title = (
                    f"`Cluster {cluster['cluster_id']:<5} "
                    f"{cluster['size']:>3} items    "
                    f"Avg. Similarity {format_percentage(cluster['avg_similarity'])}`"
                )
                with st.expander(cluster_title):
                    # Show comparison of items with biggest difference (first and last)
                    if len(cluster['texts']) >= 2:
                        # Get first and last items (most different in cluster)
                        item1_idx = cluster['indices'][0]
                        item1_text = cluster['texts'][0]
                        item2_idx = cluster['indices'][-1]
                        item2_text = cluster['texts'][-1]

                        # Get similarity score between these two items
                        similarity = None
                        for item in cluster['pairwise_similarities']:
                            if item['index'] == item1_idx:
                                similarity = item['similarities'].get(item2_idx)
                                break

                        st.caption(f"Similarity: {format_percentage(similarity)}" if similarity else "Similarity: N/A")

                        display_item_comparison(
                            df, results,
                            item1_idx, item1_text, f"First Item (Index: {item1_idx})",
                            item2_idx, item2_text, f"Last Item (Index: {item2_idx})",
                            f"overview_cluster_{cluster['cluster_id']}"
                        )
                    elif len(cluster['texts']) == 1:
                        st.markdown("**Single Item:**")
                        display_text_preview(cluster['texts'][0], max_length=300)
                    
        else:
            st.info("No similar clusters found with current threshold")

    with tab2:
        st.header("Similar Pairs")

        if not results['similar_pairs']:
            st.info("No similar pairs found with current threshold. Try lowering the similarity threshold.")
        else:
            # Filter options
            col1, col2, col3 = st.columns([2, 2, 1])
            with col1:
                st.metric("Pairs Found", len(filtered_pairs))
            with col2:
                search_term = st.text_input("🔍 Search in pairs", placeholder="Enter text to search...")
            with col3:
                top_n = st.number_input("Show top N pairs", min_value=1, max_value=len(results['similar_pairs']), value=min(50, len(results['similar_pairs'])))

            # Filter pairs
            filtered_pairs = results['similar_pairs']
            if search_term:
                filtered_pairs = [
                    p for p in filtered_pairs
                    if search_term.lower() in p['text_1'].lower() or search_term.lower() in p['text_2'].lower()
                ]

            filtered_pairs = filtered_pairs[:top_n]

            st.info(f"Showing {len(filtered_pairs)} pairs")

            pairs_df = pd.DataFrame(results['similar_pairs'])

            # Convert similarity to percentage format
            pairs_df['similarity'] = pairs_df['similarity'].apply(format_percentage)

            # Add additional column data
            if results['display_columns']:
                for col in results['display_columns']:
                    pairs_df[f"{col}_1"] = pairs_df['index_1'].apply(lambda x: df.loc[x, col] if x in df.index else None)
                    pairs_df[f"{col}_2"] = pairs_df['index_2'].apply(lambda x: df.loc[x, col] if x in df.index else None)

            csv = pairs_df.to_csv(index=False)

            st.download_button(
                label="📥 Download Similar Pairs CSV",
                data=csv,
                file_name="similar_pairs.csv",
                mime="text/csv"
            )

            st.divider()

            # Display pairs
            for i, pair in enumerate(filtered_pairs, 1):
                with st.expander(f"`Pair {i:<5} Similarity {format_percentage(pair['similarity'])}`", expanded=False):
                    display_item_comparison(
                        df, results,
                        pair['index_1'], pair['text_1'], f"Item 1 (Index: {pair['index_1']})",
                        pair['index_2'], pair['text_2'], f"Item 2 (Index: {pair['index_2']})",
                        f"pair_{i}"
                    )


            
            

    with tab3:
        col1, col2, col3, col4 = st.columns(4)
        with col1:
          st.metric("Clusters of 2 or More", len(multi_item_clusters))
        with col2:
          st.metric("Max Cluster Size", np.max([c['size'] for c in filtered_clusters]) if filtered_clusters else 0)
        with col3:
          st.metric("Avg. Cluster Size", f"{avg_cluster_size:.1f}")
        with col4:
            max_cluster_similarity = np.max([c['avg_similarity'] for c in multi_item_clusters]) if multi_item_clusters else 0
            st.metric("Max. Similarity", format_percentage(max_cluster_similarity))


        # Export clusters button at top
        clusters_export = []
        for cluster in filtered_clusters:
            for item in cluster['pairwise_similarities']:
                # Get closest match identifier (convert index to identifier value)
                closest_match = None
                match_score = None
                if item.get('closest_match') is not None:
                    closest_idx = item['closest_match']
                    if results['identifier_column'] in df.columns and closest_idx in df.index:
                        closest_match = df.loc[closest_idx, results['identifier_column']]
                    else:
                        closest_match = f"Index {closest_idx}"
                    match_score = item.get('match_score')

                row = {
                    'cluster_id': cluster['cluster_id'],
                    'cluster_size': cluster['size'],
                    'cluster_avg_similarity': format_percentage(cluster['avg_similarity']),
                }

                # Add all display columns (includes identifier column)
                if results['display_columns']:
                    for col in results['display_columns']:
                        try:
                            row[col] = df.loc[item['index'], col] if item['index'] in df.index else None
                        except (KeyError, IndexError):
                            row[col] = None

                # Add closest match and score before text column
                row['closest_match'] = closest_match
                row['match_score'] = format_percentage(match_score) if match_score is not None else None

                # Add text column
                row[results['text_column']] = item['text']

                clusters_export.append(row)

        clusters_df = pd.DataFrame(clusters_export)
        csv = clusters_df.to_csv(index=False)
        st.download_button(
            label="📥 Download Clusters CSV",
            data=csv,
            file_name="clusters.csv",
            mime="text/csv"
        )

        st.divider()

        # Filter and sort options
        col1, col2, col3 = st.columns([2, 2, 1])
        with col1:
            min_cluster_size = st.slider("Minimum cluster size", 1, 20, 2)
        with col2:
            sort_by = st.selectbox(
                "Sort by",
                options=["Size (# of items)", "Avg. Similarity"],
                index=0
            )
        with col3:
            show_clusters = st.number_input("Show top N", 1, len(filtered_clusters), min(10, len(filtered_clusters)))

        # Apply size filter
        relevant_clusters = [c for c in filtered_clusters if c['size'] >= min_cluster_size]

        sorted_clusters = sorted(relevant_clusters, key=lambda x: x['avg_similarity'], reverse=True)

        # Sort clusters based on selection
        if sort_by == "Size (# of items)":
            sorted_clusters = sorted(sorted_clusters, key=lambda x: x['size'], reverse=True)
            
        # Limit to top N
        display_clusters = sorted_clusters[:show_clusters]

        st.info(f"Showing {len(display_clusters)} clusters (sorted by {sort_by})")

        # Display clusters
        for cluster in display_clusters:
            cluster_title = (
                f"`Cluster {cluster['cluster_id']:<5} "
                f"{cluster['size']:>3} items    "
                f"Avg. Similarity {format_percentage(cluster['avg_similarity'])}`"
            )
            #cluster_title = f"Cluster {cluster['cluster_id']:<5} {cluster['size']:>3} items    Avg. Similarity {format_percentage(cluster['avg_similarity'])}"
            with st.expander(cluster_title, expanded=False):
                # Show cluster similarity statistics
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Avg. Similarity", format_percentage(cluster['avg_similarity']))
                if cluster['size'] > 2:
                    with col2:
                        st.metric("Min Similarity", format_percentage(cluster['min_similarity']))
                    with col3:
                        st.metric("Max Similarity", format_percentage(cluster['max_similarity']))

                st.divider()

                # Show full dataframe with closest match info at the top
                st.markdown("**Cluster Data:**")
                cluster_data = []
                for item in cluster['pairwise_similarities']:
                    try:
                        row = {'index': item['index']}

                        # Add identifier
                        if results['identifier_column'] in df.columns:
                            identifier_value = df.loc[item['index'], results['identifier_column']] if item['index'] in df.index else f"Index {item['index']}"
                            row['identifier'] = identifier_value

                        # Find closest match
                        if item['similarities']:
                            closest_idx = max(item['similarities'].items(), key=lambda x: x[1])
                            closest_identifier = df.loc[closest_idx[0], results['identifier_column']] if closest_idx[0] in df.index else f"Index {closest_idx[0]}"
                            row['closest_match'] = closest_identifier
                            row['match_score'] = format_percentage(closest_idx[1])
                        else:
                            row['closest_match'] = "-"
                            row['match_score'] = "-"

                        # Add other display columns
                        if results['display_columns']:
                            for col in results['display_columns']:
                                if col != results['identifier_column']:
                                    row[col] = df.loc[item['index'], col] if item['index'] in df.index else None

                        cluster_data.append(row)
                    except (KeyError, IndexError):
                        pass

                if cluster_data:
                    cluster_df = pd.DataFrame(cluster_data)
                    st.dataframe(cluster_df, width='stretch', height=min(400, 50 * len(cluster_data)))

                st.divider()

                # Show comparison of items with biggest difference (first and last)
                if len(cluster['texts']) >= 2:
                    st.markdown("**Biggest Difference in Cluster:**")

                    # Get first and last items (most different in cluster)
                    item1_idx = cluster['indices'][0]
                    item1_text = cluster['texts'][0]
                    item2_idx = cluster['indices'][-1]
                    item2_text = cluster['texts'][-1]

                    # Get similarity score between these two items
                    similarity = None
                    for item in cluster['pairwise_similarities']:
                        if item['index'] == item1_idx:
                            similarity = item['similarities'].get(item2_idx)
                            break

                    st.caption(f"Similarity: {format_percentage(similarity)}" if similarity else "Similarity: N/A")

                    display_item_comparison(
                        df, results,
                        item1_idx, item1_text, f"First Item (Index: {item1_idx})",
                        item2_idx, item2_text, f"Last Item (Index: {item2_idx})",
                        f"cluster_{cluster['cluster_id']}"
                    )
                elif len(cluster['texts']) == 1:
                    st.markdown("**Single Item:**")
                    display_text_preview(cluster['texts'][0], max_length=300)

    # Cross-group matches tab
    with tab_cross_group:
        st.header("Cross-Group Matches")
        st.markdown("Find the best match for each item in one group from items in a different group.")

        # Grouping column selector
        st.subheader("Configuration")

        # Exclude text and identifier columns from grouping options
        excluded_cols = [results['text_column'], results['identifier_column']]
        grouping_options = [col for col in df.columns if col not in excluded_cols]

        if not grouping_options:
            st.warning("⚠️ No columns available for grouping. Need at least one column besides the text and identifier columns.")
        else:
            col1, col2, col3 = st.columns(3)

            with col1:
                grouping_column = st.selectbox(
                    "Grouping column",
                    options=grouping_options,
                    help="Select the column that defines groups (e.g., 'source', 'environment')",
                    key='cross_group_grouping_column'
                )

            # Get unique groups from the data
            unique_groups = sorted(df[grouping_column].dropna().unique().astype(str).tolist())

            if len(unique_groups) < 2:
                st.warning(f"⚠️ Need at least 2 unique values in '{grouping_column}' for cross-group comparison")
            else:
                # Source and match group selectors
                

                with col2:
                    source_group = st.selectbox(
                        "Source group (compare FROM)",
                        options=unique_groups,
                        help="Select the source group to compare FROM",
                        key='tab_source_group'
                    )

                with col3:
                    # Match group - exclude source group
                    available_match_groups = [g for g in unique_groups if g != source_group]
                    if available_match_groups:
                        match_group = st.selectbox(
                            "Match group (compare TO)",
                            options=available_match_groups,
                            help="Select the target group to compare TO",
                            key='tab_match_group'
                        )
                    else:
                        st.warning("⚠️ No other groups available")
                        match_group = None

                # Run button (not full width)
                run_cross_group = st.button("🚀 Run Cross-Group Analysis", type="primary")

                if run_cross_group and source_group and match_group:
                    with st.spinner(f"Finding best matches from '{source_group}' to '{match_group}'..."):
                        # Run the cross-group analysis
                        cross_group_results = find_cross_group_matches(
                            df,
                            results['vectors'],
                            results['unique_indices'],
                            results['unique_texts'],
                            grouping_column,
                            similarity_threshold=results['similarity_threshold'],
                            source_group_filter=source_group,
                            match_group_filter=match_group
                        )

                        # Store in session state
                        st.session_state['cross_group_results'] = {
                            'results': cross_group_results,
                            'source_group': source_group,
                            'match_group': match_group
                        }
                        st.success(f"✅ Found {len(cross_group_results)} items with matches!")

                st.divider()

                # Display results if they exist
                if 'cross_group_results' in st.session_state:
                    cg_data = st.session_state['cross_group_results']
                    cross_group_results = cg_data['results']
                    source_grp = cg_data['source_group']
                    match_grp = cg_data['match_group']

                    if not cross_group_results:
                        st.info(f"No matches found between '{source_grp}' and '{match_grp}'. Try lowering the similarity threshold in the sidebar.")
                    else:
                            # Display results
                            st.info(f"📊 Comparing: **{source_grp}** → **{match_grp}**")

                            # Calculate statistics
                            all_similarities = [item['best_match']['similarity'] for item in cross_group_results]
                            avg_similarity = np.mean(all_similarities)
                            min_similarity_val = min(all_similarities)
                            max_similarity_val = max(all_similarities)

                            # Summary metrics
                            col1, col2, col3 = st.columns(3)

                            with col1:
                                st.metric("Source Items", len(cross_group_results))

                            with col2:
                                st.metric("Avg. Similarity", format_percentage(avg_similarity))

                            with col3:
                                st.metric("Similarity Range", f"{format_percentage(min_similarity_val)} - {format_percentage(max_similarity_val)}")

                            # Export button
                            st.divider()
                            cross_group_export = []
                            for item in cross_group_results:
                                best_match = item['best_match']
                                row = {
                                    'source_group': item['source_group'],
                                    'match_group': best_match['match_group'],
                                    'similarity': format_percentage(best_match['similarity']),
                                }

                                # Add source columns
                                if results['display_columns']:
                                    for col in results['display_columns']:
                                        try:
                                            row[f'source_{col}'] = df.loc[item['source_index'], col] if item['source_index'] in df.index else None
                                        except (KeyError, IndexError):
                                            row[f'source_{col}'] = None

                                # Add match columns
                                if results['display_columns']:
                                    for col in results['display_columns']:
                                        try:
                                            row[f'match_{col}'] = df.loc[best_match['match_index'], col] if best_match['match_index'] in df.index else None
                                        except (KeyError, IndexError):
                                            row[f'match_{col}'] = None

                                # Add text columns
                                row[f'source_{results["text_column"]}'] = item['source_text']
                                row[f'match_{results["text_column"]}'] = best_match['match_text']

                                cross_group_export.append(row)

                            cross_group_df = pd.DataFrame(cross_group_export)
                            csv = cross_group_df.to_csv(index=False)
                            st.download_button(
                                label="📥 Download Cross-Group Matches CSV",
                                data=csv,
                                file_name="cross_group_matches.csv",
                                mime="text/csv"
                            )

                            st.divider()

                            # Filter controls
                            col1, col2 = st.columns([3, 1])
                            with col1:
                                sidebar_threshold = results.get('similarity_threshold', 0.0)
                                min_similarity = st.slider(
                                    "Minimum similarity to display",
                                    min_value=sidebar_threshold,
                                    max_value=1.0,
                                    value=sidebar_threshold,
                                    step=0.05,
                                    help=f"Filter matches below this similarity score"
                                )
                            with col2:
                                show_top_n = st.number_input(
                                    "Show top N items",
                                    min_value=1,
                                    max_value=len(cross_group_results),
                                    value=min(50, len(cross_group_results)),
                                    step=10,
                                    help="Number of items to display"
                                )

                            # Apply filters
                            display_items = [
                                item for item in cross_group_results
                                if item['best_match']['similarity'] >= min_similarity
                            ][:show_top_n]

                            st.info(f"Showing {len(display_items)} of {len(cross_group_results)} items")

                            st.divider()

                            # Display matches
                            st.subheader(f"Match Detail `{item['source_group']}` → `{best_match['match_group']}`")

                            for i, item in enumerate(display_items, 1):
                                best_match = item['best_match']
                                similarity = best_match['similarity']

                                item_title = f"Match {i}  (Similarity: {format_percentage(similarity)})"

                                with st.expander(item_title, expanded=False):
                                    # Show similarity metric
                                    st.metric("Similarity Score", format_percentage(similarity))


                                    st.divider()

                                    # Show comparison using helper function
                                    display_item_comparison(
                                        df, results,
                                        item['source_index'], item['source_text'], f"Source ({item['source_group']})",
                                        best_match['match_index'], best_match['match_text'], f"Match ({best_match['match_group']})",
                                        f"cross_item_{i}"
                                    )

    # Visualizations tab
    with tab_viz:
        st.header("Visualizations")

        # Similarity distribution
        if filtered_pairs:
            st.subheader("Similarity Score Distribution")
            fig = create_similarity_distribution(filtered_pairs)
            if fig:
                st.plotly_chart(fig, width='stretch')

        st.divider()

        # Cluster size chart
        if filtered_clusters:
            st.subheader("Cluster Sizes")
            fig = create_cluster_size_chart(filtered_clusters)
            st.plotly_chart(fig, width='stretch')


if __name__ == "__main__":
    main()
