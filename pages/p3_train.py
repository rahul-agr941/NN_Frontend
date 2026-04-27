import io
import json

import dash
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
from dash import Input, Output, State, callback, dcc, html

import server_store

dash.register_page(__name__, path="/train", name="Train Model")

# ── Helpers ───────────────────────────────────────────────────────────────────

CHART = dict(
    paper_bgcolor="#141830",
    plot_bgcolor="#0a0e27",
    font=dict(color="#e8edf4", family="JetBrains Mono, monospace", size=11),
    margin=dict(l=50, r=20, t=40, b=50),
)
AXIS = dict(gridcolor="#1f2943", linecolor="#1f2943", zerolinecolor="#1f2943", tickcolor="#8b95a8")


def _slider_row(label, id_base, min_v, max_v, val, step, formatter=None):
    return html.Div([
        html.Label([
            label,
            html.Span(id=f"{id_base}-val", className="param-val"),
        ], className="param-label"),
        dcc.Slider(
            id=f"{id_base}-slider",
            min=min_v, max=max_v, value=val, step=step,
            marks=None,
            tooltip={"always_visible": False},
            className="range-slider",
        ),
    ], className="param-row")


# ── Layout ────────────────────────────────────────────────────────────────────

layout = html.Div([
    html.Div([
        html.H1("Train Model", className="page-title"),
        html.P("Connect to your Colab backend, review the dataset, configure hyperparameters, then train.",
               className="page-subtitle"),
    ], className="page-header"),

    # Connection
    html.Div([
        html.Div("COLAB BACKEND", className="section-label"),
        html.Div([
            html.Div(id="conn-dot", className="conn-dot"),
            html.Span(id="conn-text", children="Not connected — paste your ngrok URL below",
                      className="conn-text"),
        ], className="conn-status"),
        dcc.Input(
            id="api-url-input",
            type="text",
            placeholder="Paste ngrok URL (e.g. https://xxxx.ngrok.io)",
            debounce=True,
            className="url-input",
        ),
        html.Div(id="conn-detail", style={"fontSize": "0.78rem", "color": "#8b95a8", "marginTop": "8px"}),
    ], className="card"),

    # Dataset summary
    html.Div([
        html.Div("ACTIVE DATASET", className="section-label"),
        html.Div(id="dataset-summary"),
    ], className="card"),

    # Main train area
    html.Div([

        # Left: hyperparameters
        html.Div([
            html.Div("ARCHITECTURE", className="section-label"),
            _slider_row("Hidden Layers", "layers", 1, 6, 2, 1),
            _slider_row("Neurons per Layer (Width)", "width", 8, 256, 64, 8),
            html.Div([
                html.Label("Activation Function", className="param-label"),
                dcc.Dropdown(
                    id="activation-dd",
                    options=[
                        {"label": "ReLU", "value": "relu"},
                        {"label": "Leaky ReLU", "value": "leaky_relu"},
                        {"label": "Tanh", "value": "tanh"},
                        {"label": "GELU", "value": "gelu"},
                    ],
                    value="relu",
                    clearable=False,
                    className="dd-dark",
                ),
            ], className="param-row"),

            html.Div("TRAINING", className="section-label", style={"marginTop": "20px"}),
            _slider_row("Learning Rate", "lr", -5, -2, -3, 0.1),
            _slider_row("Epochs", "epochs", 20, 500, 100, 10),
            _slider_row("Batch Size", "batch", 16, 256, 32, 16),
            html.Div([
                html.Label("Optimizer", className="param-label"),
                dcc.Dropdown(
                    id="optimizer-dd",
                    options=[
                        {"label": "Adam", "value": "adam"},
                        {"label": "AdamW (recommended)", "value": "adamw"},
                        {"label": "SGD + Momentum", "value": "sgd"},
                    ],
                    value="adamw",
                    clearable=False,
                    className="dd-dark",
                ),
            ], className="param-row"),

            html.Div("REGULARIZATION", className="section-label", style={"marginTop": "20px"}),
            _slider_row("Dropout Rate", "dropout", 0, 0.7, 0.3, 0.05),
            _slider_row("Weight Decay (L2)", "decay", -5, -2, -4, 0.1),

            html.Button("▶  Train Model", id="train-btn", className="btn-primary train-btn",
                        disabled=True, n_clicks=0, style={"width": "100%", "marginTop": "24px"}),

            html.Div([
                html.Div("Free GPU Power:", style={"color": "#00d9ff", "fontWeight": "700"}),
                html.Div("Training runs on Google Colab's free GPU. Results appear after ~10–20 seconds.",
                         style={"color": "#8b95a8", "fontSize": "0.8rem", "marginTop": "4px"}),
            ], className="info-box"),

        ], className="card train-left"),

        # Right: status + results
        html.Div([
            html.Div([
                html.Div("TRAINING STATUS", className="section-label"),
                dcc.Loading(
                    id="train-loading",
                    type="circle",
                    color="#00d9ff",
                    children=html.Div(id="train-status", children="Connect to Colab backend first.",
                                      className="train-status"),
                ),
            ], className="card"),

            html.Div(id="train-results"),

        ], className="train-right"),

    ], className="train-grid"),

], className="page-container")


# ── Slider value display callbacks ────────────────────────────────────────────

@callback(Output("layers-val", "children"), Input("layers-slider", "value"))
def disp_layers(v): return str(int(v))

@callback(Output("width-val", "children"), Input("width-slider", "value"))
def disp_width(v): return str(int(v))

@callback(Output("lr-val", "children"), Input("lr-slider", "value"))
def disp_lr(v): return f"{10 ** float(v):.6f}"

@callback(Output("epochs-val", "children"), Input("epochs-slider", "value"))
def disp_epochs(v): return str(int(v))

@callback(Output("batch-val", "children"), Input("batch-slider", "value"))
def disp_batch(v): return str(int(v))

@callback(Output("dropout-val", "children"), Input("dropout-slider", "value"))
def disp_dropout(v): return f"{float(v):.2f}"

@callback(Output("decay-val", "children"), Input("decay-slider", "value"))
def disp_decay(v): return f"{10 ** float(v):.6f}"


# ── Connection check ──────────────────────────────────────────────────────────

@callback(
    Output("conn-dot", "className"),
    Output("conn-text", "children"),
    Output("conn-text", "className"),
    Output("conn-detail", "children"),
    Output("train-btn", "disabled"),
    Output("nn-state", "data", allow_duplicate=True),
    Input("api-url-input", "value"),
    State("nn-state", "data"),
    prevent_initial_call=True,
)
def check_connection(url, state):
    state = state or {}
    if not url or not url.strip():
        state["api_url"] = ""
        return "conn-dot", "Not connected — paste your ngrok URL below", "conn-text", "", True, state

    url = url.strip().rstrip("/")
    if not url.startswith("http"):
        url = "https://" + url

    try:
        resp = requests.get(
            f"{url}/health",
            headers={"ngrok-skip-browser-warning": "true"},
            timeout=10,
        )
        if resp.ok:
            data = resp.json()
            dataset_info = data.get("dataset", "—")
            device = data.get("device", "—")
            state["api_url"] = url
            detail = f"Backend: {dataset_info}  |  Device: {device}"
            return "conn-dot ok", "✓  Connected to Colab backend — ready to train!", "conn-text ok", detail, False, state
        raise RuntimeError(f"HTTP {resp.status_code}")
    except Exception as exc:
        state["api_url"] = ""
        return "conn-dot err", f"✗  Could not connect — {exc}", "conn-text err", "", True, state


# ── Dataset summary ───────────────────────────────────────────────────────────

@callback(
    Output("dataset-summary", "children"),
    Input("nn-state", "data"),
)
def update_dataset_summary(state):
    df = server_store.get_df()
    if df is None:
        return html.Div([
            html.Span("No dataset loaded.", style={"color": "#8b95a8"}),
            html.Span(" "),
            dcc.Link("← Upload Data", href="/", className="link-btn"),
        ])
    state = state or {}
    target = state.get("target", "—")
    features = state.get("features", [])
    dropped = state.get("dropped", [])
    active = [f for f in features if f not in dropped]
    return html.Div([
        html.Span(f"{len(df):,} rows", className="badge"),
        html.Span(f"Target: {target}", className="badge blue"),
        html.Span(f"{len(active)} features", className="badge green"),
        html.Span(f"{len(dropped)} dropped", className="badge warn") if dropped else "",
    ], className="info-badges")


# ── Training callback ─────────────────────────────────────────────────────────

@callback(
    Output("train-status", "children"),
    Output("train-status", "className"),
    Output("train-results", "children"),
    Input("train-btn", "n_clicks"),
    State("nn-state", "data"),
    State("layers-slider", "value"),
    State("width-slider", "value"),
    State("activation-dd", "value"),
    State("lr-slider", "value"),
    State("epochs-slider", "value"),
    State("batch-slider", "value"),
    State("optimizer-dd", "value"),
    State("dropout-slider", "value"),
    State("decay-slider", "value"),
    prevent_initial_call=True,
    running=[
        (Output("train-btn", "disabled"), True, False),
        (Output("train-status", "children"), "Training on Colab GPU…", ""),
        (Output("train-status", "className"), "train-status running", "train-status"),
    ],
)
def run_training(n_clicks, state, layers, width, activation, lr_exp,
                 epochs, batch, optimizer, dropout, decay_exp):
    if not n_clicks:
        return "Ready.", "train-status", ""

    state = state or {}
    api_url = state.get("api_url", "")
    if not api_url:
        return "No Colab URL set.", "train-status error", ""

    # Build processed DataFrame
    df = server_store.get_df()
    target = state.get("target")
    features = state.get("features", [])
    dropped = state.get("dropped", [])
    active_features = [f for f in features if f not in dropped]

    if df is None or not target or not active_features:
        return "Dataset or variable selection missing.", "train-status error", ""

    # Only keep active features + target
    send_cols = [c for c in active_features + [target] if c in df.columns]
    send_df = df[send_cols].copy()

    # Upload dataset to Colab
    try:
        buf = io.StringIO()
        send_df.to_csv(buf, index=False)
        csv_bytes = buf.getvalue().encode("utf-8")

        up_resp = requests.post(
            f"{api_url}/upload",
            files={"file": ("data.csv", csv_bytes, "text/csv")},
            data={"target_column": target},
            headers={"ngrok-skip-browser-warning": "true"},
            timeout=60,
        )
        if not up_resp.ok:
            err = up_resp.json().get("error", up_resp.text)
            return f"Upload failed: {err}", "train-status error", ""
        up_info = up_resp.json()
    except Exception as exc:
        return f"Upload error: {exc}", "train-status error", ""

    # Call /train
    params = {
        "num_layers": int(layers),
        "hidden_size": int(width),
        "activation": activation,
        "learning_rate": float(10 ** float(lr_exp)),
        "epochs": int(epochs),
        "batch_size": int(batch),
        "optimizer": optimizer,
        "dropout": float(dropout),
        "weight_decay": float(10 ** float(decay_exp)),
    }
    try:
        tr_resp = requests.post(
            f"{api_url}/train",
            json=params,
            headers={"Content-Type": "application/json", "ngrok-skip-browser-warning": "true"},
            timeout=300,
        )
        if not tr_resp.ok:
            err = tr_resp.json().get("error", tr_resp.text)
            return f"Training failed: {err}", "train-status error", ""
        results = tr_resp.json()
    except Exception as exc:
        return f"Training error: {exc}", "train-status error", ""

    stopped = results.get("model_info", {}).get("stopped_at_epoch", epochs)
    status_text = f"✓  Training complete — stopped at epoch {stopped}"
    results_content = _build_results(results, up_info, params)
    return status_text, "train-status done", results_content


# ── Results builder ───────────────────────────────────────────────────────────

def _metric_card(label, value):
    return html.Div([
        html.Div(value, className="metric-val"),
        html.Div(label, className="metric-lbl"),
    ], className="metric-card")


def _build_results(results, up_info, params):
    nn = results.get("final_metrics", {})
    xgb = results.get("xgboost_benchmark", {})
    history = results.get("training_history", {})
    model_info = results.get("model_info", {})

    # ── Upload info ─────────────────────────────────────────────
    upload_info = html.Div([
        html.Span(f"Sent: {up_info.get('n_samples', '?'):,} rows", className="badge"),
        html.Span(f"{up_info.get('n_features', '?')} features", className="badge green"),
        html.Span(f"{up_info.get('n_classes', '?')} classes", className="badge blue"),
        html.Span(f"Train {up_info.get('train_size', '?')} / Val {up_info.get('val_size', '?')} / Test {up_info.get('test_size', '?')}",
                  className="badge"),
    ], className="info-badges")

    # ── NN metrics ───────────────────────────────────────────────
    nn_cards = html.Div([
        _metric_card("Test Accuracy", f"{nn.get('test_accuracy', 0) * 100:.1f}%"),
        _metric_card("AUC-ROC",       f"{nn.get('auc_roc', 0):.3f}"),
        _metric_card("Precision",     f"{nn.get('precision', 0) * 100:.1f}%"),
        _metric_card("Recall",        f"{nn.get('recall', 0) * 100:.1f}%"),
        _metric_card("F1 Score",      f"{nn.get('f1', 0):.3f}"),
        _metric_card("Parameters",    f"{model_info.get('total_params', 0):,}"),
    ], className="metric-grid")

    # ── XGBoost metrics ──────────────────────────────────────────
    xgb_cards = html.Div([
        _metric_card("Test Accuracy", f"{xgb.get('test_accuracy', 0) * 100:.1f}%"),
        _metric_card("AUC-ROC",       f"{xgb.get('auc_roc', 0):.3f}"),
        _metric_card("Precision",     f"{xgb.get('precision', 0) * 100:.1f}%"),
        _metric_card("Recall",        f"{xgb.get('recall', 0) * 100:.1f}%"),
        _metric_card("F1 Score",      f"{xgb.get('f1', 0):.3f}"),
    ], className="metric-grid")

    # ── NN vs XGBoost comparison table ───────────────────────────
    rows_data = [
        ("Test Accuracy", nn.get("test_accuracy", 0), xgb.get("test_accuracy", 0), True),
        ("AUC-ROC",       nn.get("auc_roc", 0),       xgb.get("auc_roc", 0),       False),
        ("Precision",     nn.get("precision", 0),     xgb.get("precision", 0),     True),
        ("Recall",        nn.get("recall", 0),         xgb.get("recall", 0),         True),
        ("F1 Score",      nn.get("f1", 0),             xgb.get("f1", 0),             False),
    ]
    eps = 0.0005
    table_rows = []
    for label, nn_v, xgb_v, pct in rows_data:
        fmt = lambda v: f"{v * 100:.1f}%" if pct else f"{v:.3f}"
        nn_win = nn_v > xgb_v + eps
        xg_win = xgb_v > nn_v + eps
        winner = "NN" if nn_win else ("XGBoost" if xg_win else "Tie")
        w_color = "#00ff88" if nn_win else ("#ff9d00" if xg_win else "#8b95a8")
        table_rows.append(html.Tr([
            html.Td(label, style={"color": "#8b95a8"}),
            html.Td(fmt(xgb_v), style={"color": "#ff9d00" if xg_win else "#e8edf4", "textAlign": "center"}),
            html.Td(fmt(nn_v),  style={"color": "#00ff88" if nn_win else "#e8edf4", "textAlign": "center"}),
            html.Td(winner, style={"color": w_color, "textAlign": "center", "fontWeight": "700"}),
        ]))

    comparison_table = html.Div([
        html.Div("NN vs XGBoost Benchmark", className="sub-section-label"),
        html.Table([
            html.Thead(html.Tr([
                html.Th("Metric"),
                html.Th("XGBoost", style={"textAlign": "center", "color": "#ff9d00"}),
                html.Th("Neural Network", style={"textAlign": "center", "color": "#00ff88"}),
                html.Th("Winner", style={"textAlign": "center"}),
            ])),
            html.Tbody(table_rows),
        ], className="results-table"),
    ], className="card")

    # ── Loss curve ───────────────────────────────────────────────
    loss_fig = go.Figure()
    if history.get("epochs"):
        loss_fig.add_trace(go.Scatter(
            x=history["epochs"], y=history["train_loss"],
            mode="lines", name="Train Loss",
            line=dict(color="#00d9ff", width=2),
            fill="tozeroy", fillcolor="rgba(0,217,255,0.05)",
        ))
        loss_fig.add_trace(go.Scatter(
            x=history["epochs"], y=history["val_loss"],
            mode="lines", name="Val Loss",
            line=dict(color="#b847ff", width=2),
            fill="tozeroy", fillcolor="rgba(184,71,255,0.05)",
        ))
    loss_fig.update_layout(
        **CHART,
        title=dict(text="Training Progress — Loss Curves", font=dict(color="#e8edf4", size=13)),
        xaxis={**AXIS, "title": "Epoch"},
        yaxis={**AXIS, "title": "Loss"},
        legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="#1f2943",
                    font=dict(color="#e8edf4", size=10)),
        height=380,
    )

    return html.Div([
        html.Div("Dataset Sent to Colab", className="results-label"),
        upload_info,
        html.Div("Neural Network Results", className="results-label"),
        html.Div(nn_cards, className="card"),
        html.Div("XGBoost Benchmark", className="results-label"),
        html.Div(xgb_cards, className="card"),
        comparison_table,
        html.Div("Training Progress", className="results-label"),
        html.Div(dcc.Graph(figure=loss_fig, config={"displayModeBar": False}), className="card"),
    ])
