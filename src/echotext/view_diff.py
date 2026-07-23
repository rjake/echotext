import difflib
from IPython.display import HTML

def view_diff(text_1, text_2, label_1="Original", label_2="Modified", title=None):
    """
    Renders a side-by-side diff in Streamlit with wrapping and dynamic height.
    """
    # 1. prepare the data
    lines_1 = text_1.splitlines()
    lines_2 = text_2.splitlines()
    
    # 2. configure the differ
    # wrapcolumn forces long SQL lines to wrap instead of causing horizontal scroll
    differ = difflib.HtmlDiff(wrapcolumn=80)
    
    # context=True shows only changed lines + a few lines of padding (numlines)
    
    diff_table = differ.make_table(
        lines_1,
        lines_2,
        fromdesc=label_1,
        todesc=label_2,
        numlines=3
    )

    # 3. define internal css (replaces the style.css file)
    diff_css = """
    <style>
        table.diff { font-family: monospace; border: 1px solid #e6e9ef; width: 100%; border-collapse: collapse; }
        td { vertical-align: top; font-size: 12px; }
        .diff_header { background-color: #f0f2f6; color: #555; text-align: right; width: 30px; padding: 0 5px; }
        .diff_next { display: none; } /* hide the 'next' navigation links */
        .diff_add { background-color: green; }
        .diff_chg { background-color: red; }
        .diff_sub { background-color: orange; }
        body { margin: 0; padding: 0; }
    </style>
    """

    # 4. calculate height and wrap in iframe
    use_title = title or '' 
    full_html = f"""
    <html>
        <head>{diff_css}</head>
        <p>{use_title}</p>
        <body>{diff_table}</body>
    </html>
    """
    
    return HTML(full_html)

