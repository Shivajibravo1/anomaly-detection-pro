import plotly.express as px

def fig_bytes(fig):
    try:
        return fig.to_image(format="png")
    except Exception:
        return None

def bar_counts(series, title, labels):
    fig = px.bar(series, x=series.index, y=series.values, title=title, labels=labels, text=series.values)
    fig.update_traces(textposition="outside")
    return fig

def hist_scores(df, score_col, title):
    return px.histogram(df, x=score_col, nbins=40, title=title)
