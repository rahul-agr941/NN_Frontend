import base64
import io

import dash
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, State, callback, dcc, html

import server_store

dash.register_page(__name__, path="/", name="Upload")

layout = html.Div([
    dcc.Location(id="p1-nav"),

    html.Div([
        html.H1("Upload Dataset", className="page-title"),
        html.P("Upload your CSV or Excel file, then choose which column to predict and which to use as inputs.",
               className="page-subtitle"),
    ], className="page-header"),

    # ── Step 1: file upload ─────────────────────────────────────
    html.Div([
        html.Div("STEP 1 — LOAD DATA", className="section-label"),
        html.H3("Choose a File", className="section-title"),
        dcc.Upload(
            id="upload-data",
            children=html.Div([
                html.Div("📂", className="upload-icon"),
                html.Div("Drag & drop or click to browse", className="upload-text"),
                html.Div("CSV or Excel (.xlsx / .xls) files supported", className="upload-hint"),
            ], className="upload-inner"),
            className="upload-zone",
            multiple=False,
        ),
        html.Div(id="upload-status"),
    ], className="card"),

    # ── Step 2: preview + variable selection ────────────────────
    html.Div(id="step2-section", style={"display": "none"}, children=[

        # Dataset preview
        html.Div([
            html.Div("DATASET PREVIEW", className="section-label"),
            html.Div(id="dataset-info-badges", className="info-badges"),
            html.Div(id="preview-table"),
        ], className="card"),

        # Variable selection
        html.Div([
            html.Div("STEP 2 — SELECT VARIABLES", className="section-label"),
            html.H3("Choose Target & Features", className="section-title"),
            html.Div([

                # Left: dependent variable
                html.Div([
                    html.Label("Dependent Variable (Target)", className="field-label"),
                    html.P("The column your model will predict", className="field-hint"),
                    dcc.Dropdown(
                        id="target-dropdown",
                        placeholder="Select target column…",
                        clearable=False,
                        className="dd-dark",
                    ),
                    html.Div(id="target-info", className="target-info"),
                ], className="var-col"),

                # Right: independent variables
                html.Div([
                    html.Label("Independent Variables (Features)", className="field-label"),
                    html.P("Columns used to predict the target — deselect any you want to exclude",
                           className="field-hint"),
                    html.Div([
                        html.Button("Select All", id="sel-all-btn", className="btn-tiny", n_clicks=0),
                        html.Button("Deselect All", id="desel-all-btn", className="btn-tiny", n_clicks=0),
                    ], className="checklist-controls"),
                    html.Div(
                        dcc.Checklist(
                            id="features-checklist",
                            options=[],
                            value=[],
                            inputClassName="feat-checkbox",
                            labelClassName="feat-label",
                        ),
                        className="checklist-scroll",
                    ),
                    html.Div(id="feat-count", className="feat-count"),
                ], className="var-col feat-col"),

            ], className="var-grid"),
        ], className="card"),

        # Proceed
        html.Div([
            html.Button(
                "Proceed to Data Audit →",
                id="proceed-btn",
                className="btn-primary",
                disabled=True,
                n_clicks=0,
            ),
            html.Div(id="proceed-msg"),
        ], className="card proceed-card"),
    ]),
], className="page-container")


# ── Helpers ─────────────────────────────────────────────────────────────────

def _parse_file(contents: str, filename: str) -> pd.DataFrame:
    _, content_string = contents.split(",", 1)
    decoded = base64.b64decode(content_string)
    name = filename.lower()
    if name.endswith(".csv"):
        return pd.read_csv(io.StringIO(decoded.decode("utf-8", errors="replace")))
    elif name.endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(decoded))
    raise ValueError(f"Unsupported file type: {filename}")


def _preview_figure(df: pd.DataFrame, max_rows: int = 8) -> go.Figure:
    preview = df.head(max_rows).astype(str)
    fig = go.Figure(go.Table(
        header=dict(
            values=list(preview.columns),
            fill_color="#1f2943",
            font=dict(color="#00d9ff", size=11, family="JetBrains Mono, monospace"),
            align="left", height=32,
        ),
        cells=dict(
            values=[preview[c] for c in preview.columns],
            fill_color=[["#0d1226" if i % 2 == 0 else "#0a0e27" for i in range(len(preview))]
                        for _ in preview.columns],
            font=dict(color="#e8edf4", size=10, family="JetBrains Mono, monospace"),
            align="left", height=27,
        ),
    ))
    fig.update_layout(
        paper_bgcolor="#141830", plot_bgcolor="#141830",
        margin=dict(l=0, r=0, t=0, b=0),
        height=max(180, 32 + max_rows * 27 + 24),
    )
    return fig


# ── Callbacks ────────────────────────────────────────────────────────────────

@callback(
    Output("upload-status", "children"),
    Output("step2-section", "style"),
    Output("dataset-info-badges", "children"),
    Output("preview-table", "children"),
    Output("target-dropdown", "options"),
    Input("upload-data", "contents"),
    State("upload-data", "filename"),
    prevent_initial_call=True,
)
def handle_upload(contents, filename):
    if not contents:
        return "", {"display": "none"}, "", "", []

    try:
        df = _parse_file(contents, filename)
    except Exception as exc:
        status = html.Div(f"✗ {exc}", className="upload-msg error")
        return status, {"display": "none"}, "", "", []

    server_store.set_df(df)
    n_rows, n_cols = df.shape
    n_num = df.select_dtypes(include="number").shape[1]
    n_cat = n_cols - n_num
    n_missing = int(df.isna().sum().sum())
    n_dup = int(df.duplicated().sum())

    status = html.Div(f"✓  {filename}  loaded successfully", className="upload-msg success")

    badges = [
        html.Span(f"{n_rows:,} rows", className="badge"),
        html.Span(f"{n_cols} columns", className="badge"),
        html.Span(f"{n_num} numeric", className="badge blue"),
        html.Span(f"{n_cat} categorical", className="badge purple"),
        html.Span(f"{n_missing} missing", className=f"badge {'alert' if n_missing else 'green'}"),
        html.Span(f"{n_dup} duplicates", className=f"badge {'warn' if n_dup else 'green'}"),
    ]

    preview = dcc.Graph(
        figure=_preview_figure(df),
        config={"displayModeBar": False},
    )

    col_opts = [{"label": c, "value": c} for c in df.columns]
    return status, {"display": "block"}, badges, preview, col_opts


@callback(
    Output("features-checklist", "options"),
    Output("features-checklist", "value"),
    Output("target-info", "children"),
    Input("target-dropdown", "value"),
    prevent_initial_call=True,
)
def update_features(target):
    df = server_store.get_df()
    if df is None or not target:
        return [], [], ""

    other_cols = [c for c in df.columns if c != target]
    opts = [{"label": c, "value": c} for c in other_cols]

    # Target info
    col = df[target]
    n_unique = col.nunique()
    dtype = str(col.dtype)
    classes = col.unique().tolist()[:6]
    class_str = ", ".join(str(c) for c in classes)
    if len(col.unique()) > 6:
        class_str += " …"
    info = html.Div([
        html.Span(f"dtype: {dtype}", className="badge"),
        html.Span(f"{n_unique} unique values", className="badge blue"),
        html.Div(f"Values: {class_str}", className="target-classes"),
    ], className="info-badges" , style={"marginTop": "10px"})

    return opts, other_cols, info


@callback(
    Output("features-checklist", "value", allow_duplicate=True),
    Input("sel-all-btn", "n_clicks"),
    State("features-checklist", "options"),
    prevent_initial_call=True,
)
def select_all(_, opts):
    return [o["value"] for o in (opts or [])]


@callback(
    Output("features-checklist", "value", allow_duplicate=True),
    Input("desel-all-btn", "n_clicks"),
    prevent_initial_call=True,
)
def deselect_all(_):
    return []


@callback(
    Output("feat-count", "children"),
    Input("features-checklist", "value"),
)
def update_count(vals):
    n = len(vals) if vals else 0
    return f"{n} feature{'s' if n != 1 else ''} selected"


@callback(
    Output("proceed-btn", "disabled"),
    Input("target-dropdown", "value"),
    Input("features-checklist", "value"),
)
def toggle_proceed(target, features):
    return not (target and features and len(features) >= 1)


@callback(
    Output("nn-state", "data", allow_duplicate=True),
    Output("p1-nav", "href"),
    Input("proceed-btn", "n_clicks"),
    State("target-dropdown", "value"),
    State("features-checklist", "value"),
    State("nn-state", "data"),
    prevent_initial_call=True,
)
def save_and_proceed(n_clicks, target, features, state):
    if not n_clicks:
        return dash.no_update, dash.no_update
    state = state or {}
    state["target"] = target
    state["features"] = features or []
    state["dropped"] = []
    return state, "/audit"
