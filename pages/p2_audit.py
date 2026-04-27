import dash
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Input, Output, State, callback, dcc, html
from scipy.stats import skew as scipy_skew

import server_store

dash.register_page(__name__, path="/audit", name="Data Audit")

# ── Shared chart layout ──────────────────────────────────────────────────────

CHART = dict(
    paper_bgcolor="#141830",
    plot_bgcolor="#0a0e27",
    font=dict(color="#e8edf4", family="JetBrains Mono, monospace", size=11),
    margin=dict(l=50, r=20, t=40, b=50),
    colorway=["#00d9ff", "#b847ff", "#00ff88", "#ff9d00", "#ff4757"],
)
AXIS = dict(gridcolor="#1f2943", linecolor="#1f2943", zerolinecolor="#1f2943", tickcolor="#8b95a8")

COLORS = ["#00d9ff", "#b847ff", "#00ff88", "#ff9d00", "#ff4757",
          "#a0e040", "#40c0e0", "#e040a0", "#c0a040", "#40e0a0"]


def _chart_fig(**extra):
    layout = {**CHART, **extra}
    return layout


# ── Layout ───────────────────────────────────────────────────────────────────

layout = html.Div([
    dcc.Location(id="p2-nav"),

    html.Div([
        html.H1("Data Audit", className="page-title"),
        html.Div(id="audit-header-info", className="page-subtitle"),
    ], className="page-header"),

    html.Div(id="audit-no-data", children=html.Div([
        html.Div("⚠", style={"fontSize": "2rem", "marginBottom": "12px", "color": "#ff9d00"}),
        html.Div("No dataset loaded yet.", style={"color": "#8b95a8"}),
        dcc.Link("← Go to Upload", href="/", className="link-btn"),
    ], className="empty-state"), style={"display": "none"}),

    # Tabs
    html.Div([
        dcc.Tabs(
            id="audit-tabs",
            value="overview",
            className="custom-tabs",
            children=[
                dcc.Tab(label="Overview",          value="overview",  className="ctab", selected_className="ctab-sel"),
                dcc.Tab(label="Descriptive Stats", value="desc",      className="ctab", selected_className="ctab-sel"),
                dcc.Tab(label="Distributions",     value="dist",      className="ctab", selected_className="ctab-sel"),
                dcc.Tab(label="Correlations",      value="corr",      className="ctab", selected_className="ctab-sel"),
                dcc.Tab(label="Data Quality",      value="quality",   className="ctab", selected_className="ctab-sel"),
            ],
        ),
        html.Div(id="audit-tab-content", className="tab-body"),
    ], className="card", id="audit-card"),

    # Drop variables
    html.Div([
        html.Div("DROP VARIABLES", className="section-label"),
        html.H3("Exclude Columns Before Training", className="section-title"),
        html.P(
            "Select features to remove based on your audit findings. "
            "Dropped columns are excluded from training but not deleted from the dataset.",
            className="field-hint",
        ),
        html.Div([
            html.Div([
                dcc.Dropdown(
                    id="drop-dropdown",
                    options=[],
                    value=[],
                    multi=True,
                    placeholder="Select columns to drop…",
                    className="dd-dark",
                    style={"flex": "1"},
                ),
                html.Button("Apply Drops", id="apply-drops-btn", className="btn-outline", n_clicks=0),
                html.Button("Reset", id="reset-drops-btn", className="btn-tiny", n_clicks=0),
            ], className="drop-controls"),
            html.Div(id="dropped-tags", className="dropped-tags"),
        ]),
    ], className="card"),

    # Proceed to training
    html.Div([
        html.Div(id="proceed-summary", className="proceed-summary"),
        html.Button(
            "Proceed to Training →",
            id="p2-proceed-btn",
            className="btn-primary",
            n_clicks=0,
        ),
    ], className="card proceed-card"),

], className="page-container")


# ── Helper: get active dataframe ─────────────────────────────────────────────

def _active_df(state: dict) -> tuple[pd.DataFrame | None, list, str | None, list]:
    """Returns (df_active, active_features, target, dropped)."""
    df = server_store.get_df()
    if df is None or not state:
        return None, [], None, []
    target = state.get("target")
    features = state.get("features") or []
    dropped = state.get("dropped") or []
    active_features = [f for f in features if f not in dropped]
    cols = active_features + ([target] if target else [])
    available = [c for c in cols if c in df.columns]
    return df[available].copy() if available else df.copy(), active_features, target, dropped


# ── Tab: Overview ─────────────────────────────────────────────────────────────

def _render_overview(df, active_features, target):
    n_rows, _ = df.shape
    n_num = df[active_features].select_dtypes(include="number").shape[1] if active_features else 0
    n_cat = len(active_features) - n_num
    total_cells = n_rows * len(active_features) if active_features else 1
    n_missing = int(df[active_features].isna().sum().sum()) if active_features else 0
    n_dup = int(df.duplicated().sum())
    missing_pct = round(n_missing / total_cells * 100, 1)

    def kpi(val, lbl, cls=""):
        return html.Div([
            html.Div(str(val), className="kpi-val"),
            html.Div(lbl, className="kpi-lbl"),
        ], className=f"kpi-card {cls}")

    kpis = html.Div([
        kpi(f"{n_rows:,}", "Rows"),
        kpi(len(active_features), "Features"),
        kpi(n_num, "Numeric", "good"),
        kpi(n_cat, "Categorical", "good" if n_cat == 0 else ""),
        kpi(f"{missing_pct}%", "Missing", "alert" if missing_pct > 5 else ("warn" if missing_pct > 0 else "good")),
        kpi(n_dup, "Duplicates", "warn" if n_dup > 0 else "good"),
    ], className="kpi-grid")

    # Dtype table
    all_cols = active_features + ([target] if target and target in df.columns else [])
    rows = []
    for col in all_cols:
        s = df[col]
        rows.append({
            "Column": col,
            "Role": "Target" if col == target else "Feature",
            "Dtype": str(s.dtype),
            "Unique": s.nunique(),
            "Missing": int(s.isna().sum()),
            "Missing %": f"{s.isna().mean() * 100:.1f}%",
            "Sample": str(s.dropna().iloc[0]) if len(s.dropna()) else "—",
        })
    dtype_df = pd.DataFrame(rows)

    cell_colors = []
    for col_name in dtype_df.columns:
        col_vals = []
        for _, row in dtype_df.iterrows():
            if col_name == "Role":
                col_vals.append("#1a1060" if row["Role"] == "Target" else "#0a0e27")
            elif col_name == "Missing %" and row["Missing"] > 0:
                col_vals.append("rgba(255,71,87,0.08)")
            else:
                col_vals.append("#0a0e27")
        cell_colors.append(col_vals)

    dtype_fig = go.Figure(go.Table(
        header=dict(
            values=list(dtype_df.columns),
            fill_color="#1f2943",
            font=dict(color="#00d9ff", size=11, family="JetBrains Mono, monospace"),
            align="left", height=32,
        ),
        cells=dict(
            values=[dtype_df[c] for c in dtype_df.columns],
            fill_color=cell_colors,
            font=dict(color="#e8edf4", size=10, family="JetBrains Mono, monospace"),
            align="left", height=27,
        ),
    ))
    dtype_fig.update_layout(
        paper_bgcolor="#141830", plot_bgcolor="#141830",
        margin=dict(l=0, r=0, t=10, b=0),
        height=max(200, 32 + len(rows) * 27 + 24),
    )

    return html.Div([
        kpis,
        html.Div("Column Details", className="sub-section-label"),
        dcc.Graph(figure=dtype_fig, config={"displayModeBar": False}),
    ])


# ── Tab: Descriptive Stats ────────────────────────────────────────────────────

def _render_desc_stats(df, active_features):
    num_cols = [c for c in active_features if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    cat_cols = [c for c in active_features if c in df.columns and not pd.api.types.is_numeric_dtype(df[c])]

    sections = []

    if num_cols:
        desc = df[num_cols].describe().T.round(4).reset_index().rename(columns={"index": "Feature"})
        fig = go.Figure(go.Table(
            header=dict(
                values=list(desc.columns),
                fill_color="#1f2943",
                font=dict(color="#00d9ff", size=11, family="JetBrains Mono, monospace"),
                align="left", height=32,
            ),
            cells=dict(
                values=[desc[c] for c in desc.columns],
                fill_color=[["#0d1226" if i % 2 == 0 else "#0a0e27" for i in range(len(desc))]
                            for _ in desc.columns],
                font=dict(color="#e8edf4", size=10, family="JetBrains Mono, monospace"),
                align="left", height=27,
            ),
        ))
        fig.update_layout(
            paper_bgcolor="#141830", plot_bgcolor="#141830",
            margin=dict(l=0, r=0, t=10, b=0),
            height=max(200, 32 + len(desc) * 27 + 24),
        )
        sections.append(html.Div("Numeric Features — Descriptive Statistics", className="sub-section-label"))
        sections.append(dcc.Graph(figure=fig, config={"displayModeBar": False}))

    if cat_cols:
        cat_rows = []
        for col in cat_cols:
            s = df[col]
            top = s.value_counts().idxmax() if len(s.dropna()) else "—"
            cat_rows.append({
                "Feature": col,
                "Count": len(s),
                "Unique": s.nunique(),
                "Missing": int(s.isna().sum()),
                "Missing %": f"{s.isna().mean() * 100:.1f}%",
                "Most Frequent": str(top),
                "Freq Count": int(s.value_counts().iloc[0]) if len(s.dropna()) else 0,
            })
        cat_df = pd.DataFrame(cat_rows)
        fig2 = go.Figure(go.Table(
            header=dict(
                values=list(cat_df.columns),
                fill_color="#1f2943",
                font=dict(color="#b847ff", size=11, family="JetBrains Mono, monospace"),
                align="left", height=32,
            ),
            cells=dict(
                values=[cat_df[c] for c in cat_df.columns],
                fill_color=[["#0d1226" if i % 2 == 0 else "#0a0e27" for i in range(len(cat_df))]
                            for _ in cat_df.columns],
                font=dict(color="#e8edf4", size=10, family="JetBrains Mono, monospace"),
                align="left", height=27,
            ),
        ))
        fig2.update_layout(
            paper_bgcolor="#141830", plot_bgcolor="#141830",
            margin=dict(l=0, r=0, t=10, b=0),
            height=max(200, 32 + len(cat_df) * 27 + 24),
        )
        sections.append(html.Div("Categorical Features", className="sub-section-label"))
        sections.append(dcc.Graph(figure=fig2, config={"displayModeBar": False}))

    if not sections:
        return html.Div("No features selected.", className="empty-msg")
    return html.Div(sections)


# ── Tab: Distributions ────────────────────────────────────────────────────────

def _render_distributions_layout(df, active_features, target):
    """Returns layout with a dropdown and placeholder; actual chart rendered by callback."""
    all_cols = active_features + ([target] if target and target in df.columns else [])
    opts = [{"label": c, "value": c} for c in all_cols]
    default = active_features[0] if active_features else (all_cols[0] if all_cols else None)
    return html.Div([
        html.Div([
            html.Label("Select Feature", className="field-label", style={"display": "inline-block", "marginRight": "12px"}),
            dcc.Dropdown(
                id="dist-feature-dropdown",
                options=opts,
                value=default,
                clearable=False,
                className="dd-dark",
                style={"width": "340px", "display": "inline-block"},
            ),
        ], style={"marginBottom": "20px"}),
        html.Div(id="dist-chart-area"),
    ])


@callback(
    Output("dist-chart-area", "children"),
    Input("dist-feature-dropdown", "value"),
    State("nn-state", "data"),
    prevent_initial_call=True,
)
def render_dist_chart(feature, state):
    if not feature:
        return ""
    df_full = server_store.get_df()
    if df_full is None:
        return ""
    target = (state or {}).get("target")
    df = df_full

    is_num = pd.api.types.is_numeric_dtype(df[feature])
    is_target = feature == target

    if is_num:
        color_col = target if target and target in df.columns and not is_target else None
        # Histogram
        hist_fig = px.histogram(
            df, x=feature,
            color=color_col,
            marginal="box",
            barmode="overlay",
            color_discrete_sequence=COLORS,
            opacity=0.8,
        )
        hist_fig.update_layout(
            **CHART,
            title=dict(text=f"Distribution — {feature}", font=dict(color="#e8edf4", size=13)),
            xaxis={**AXIS, "title": feature},
            yaxis={**AXIS, "title": "Count"},
            legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="#1f2943",
                        font=dict(color="#e8edf4", size=10)),
            height=400,
        )

        # Box per class
        if color_col:
            box_fig = px.box(
                df, x=color_col, y=feature,
                color=color_col,
                color_discrete_sequence=COLORS,
                points="outliers",
            )
            box_fig.update_layout(
                **CHART,
                title=dict(text=f"Box Plot by Target Class — {feature}", font=dict(color="#e8edf4", size=13)),
                xaxis={**AXIS, "title": "Class"},
                yaxis={**AXIS, "title": feature},
                showlegend=False,
                height=360,
            )
            return html.Div([
                dcc.Graph(figure=hist_fig, config={"displayModeBar": False}),
                dcc.Graph(figure=box_fig, config={"displayModeBar": False}),
            ])
        return dcc.Graph(figure=hist_fig, config={"displayModeBar": False})

    else:
        # Categorical: bar chart of value counts
        vc = df[feature].value_counts().head(30).reset_index()
        vc.columns = ["value", "count"]
        bar_fig = px.bar(
            vc, x="value", y="count",
            color_discrete_sequence=["#00d9ff"],
        )
        bar_fig.update_layout(
            **CHART,
            title=dict(text=f"Value Counts — {feature}", font=dict(color="#e8edf4", size=13)),
            xaxis={**AXIS, "title": feature, "tickangle": -30},
            yaxis={**AXIS, "title": "Count"},
            height=380,
        )
        return dcc.Graph(figure=bar_fig, config={"displayModeBar": False})


# ── Tab: Correlations ─────────────────────────────────────────────────────────

def _render_correlations(df, active_features, target):
    num_cols = [c for c in active_features if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]

    if len(num_cols) < 2:
        return html.Div("Need at least 2 numeric features for correlation analysis.", className="empty-msg")

    # Cap at 40 features for readability
    if len(num_cols) > 40:
        num_cols = num_cols[:40]

    corr_matrix = df[num_cols].corr()

    heatmap_fig = px.imshow(
        corr_matrix,
        color_continuous_scale=[[0, "#b847ff"], [0.5, "#141830"], [1, "#00d9ff"]],
        zmin=-1, zmax=1,
        aspect="auto",
    )
    heatmap_fig.update_layout(
        **CHART,
        title=dict(text="Pearson Correlation Heatmap", font=dict(color="#e8edf4", size=13)),
        coloraxis_colorbar=dict(
            tickfont=dict(color="#8b95a8", size=10),
            title=dict(text="r", font=dict(color="#8b95a8")),
        ),
        height=max(400, len(num_cols) * 20 + 100),
        xaxis=dict(tickfont=dict(size=9, color="#8b95a8")),
        yaxis=dict(tickfont=dict(size=9, color="#8b95a8")),
    )

    charts = [
        html.Div("Feature–Feature Correlation", className="sub-section-label"),
        dcc.Graph(figure=heatmap_fig, config={"displayModeBar": False}),
    ]

    # Feature–target correlation bar chart
    if target and target in df.columns:
        t_series = df[target]
        if not pd.api.types.is_numeric_dtype(t_series):
            from sklearn.preprocessing import LabelEncoder
            t_enc = pd.Series(LabelEncoder().fit_transform(t_series.fillna("__NA__")))
        else:
            t_enc = t_series

        correlations = {}
        for col in num_cols:
            try:
                mask = df[col].notna() & t_enc.notna()
                if mask.sum() > 5:
                    r = float(np.corrcoef(df.loc[mask, col], t_enc[mask])[0, 1])
                    correlations[col] = round(r, 4)
            except Exception:
                pass

        if correlations:
            corr_series = pd.Series(correlations).sort_values(key=abs, ascending=True)
            colors_bar = ["#00d9ff" if v >= 0 else "#b847ff" for v in corr_series.values]

            bar_fig = go.Figure(go.Bar(
                x=corr_series.values,
                y=corr_series.index,
                orientation="h",
                marker_color=colors_bar,
                text=[f"{v:+.3f}" for v in corr_series.values],
                textposition="outside",
                textfont=dict(size=9, color="#8b95a8"),
            ))
            bar_fig.update_layout(
                **CHART,
                title=dict(text=f"Correlation with Target: {target}", font=dict(color="#e8edf4", size=13)),
                xaxis={**AXIS, "title": "Pearson r", "range": [-1.1, 1.1]},
                yaxis={**AXIS, "title": ""},
                height=max(350, len(corr_series) * 22 + 80),
            )
            charts.append(html.Div("Feature–Target Correlation", className="sub-section-label"))
            charts.append(dcc.Graph(figure=bar_fig, config={"displayModeBar": False}))

    return html.Div(charts)


# ── Tab: Data Quality ─────────────────────────────────────────────────────────

def _render_quality(df, active_features, target):
    all_cols = active_features + ([target] if target and target in df.columns else [])
    num_cols = [c for c in active_features if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    n = len(df)
    charts = []

    # ── Missing values bar ──────────────────────────────────────
    missing = {c: int(df[c].isna().sum()) for c in all_cols if df[c].isna().sum() > 0}
    if missing:
        mv_df = pd.DataFrame(
            [(c, v, round(v / n * 100, 1)) for c, v in missing.items()],
            columns=["Feature", "Count", "Pct"]
        ).sort_values("Pct", ascending=False)

        mv_fig = go.Figure(go.Bar(
            x=mv_df["Feature"], y=mv_df["Pct"],
            marker_color="#ff4757",
            text=[f"{p}%" for p in mv_df["Pct"]],
            textposition="outside",
            textfont=dict(size=9, color="#8b95a8"),
        ))
        mv_fig.update_layout(
            **CHART,
            title=dict(text="Missing Values per Feature (%)", font=dict(color="#e8edf4", size=13)),
            xaxis={**AXIS, "tickangle": -30},
            yaxis={**AXIS, "title": "% Missing"},
            height=360,
        )
        charts.append(html.Div("Missing Values", className="sub-section-label"))
        charts.append(dcc.Graph(figure=mv_fig, config={"displayModeBar": False}))
    else:
        charts.append(html.Div("✓ No missing values found.", className="quality-ok"))

    # ── Skewness bar ────────────────────────────────────────────
    if num_cols:
        skew_data = []
        for col in num_cols:
            col_data = df[col].dropna()
            if len(col_data) > 3:
                s = float(scipy_skew(col_data))
                level = "high" if abs(s) > 1 else ("moderate" if abs(s) > 0.5 else "low")
                skew_data.append({"Feature": col, "Skew": round(s, 3), "Level": level})

        if skew_data:
            skew_df = pd.DataFrame(skew_data).sort_values("Skew", key=abs, ascending=False).head(20)
            skew_colors = {
                "high": "#ff4757", "moderate": "#ff9d00", "low": "#00ff88"
            }
            bar_colors = [skew_colors[lvl] for lvl in skew_df["Level"]]

            sk_fig = go.Figure(go.Bar(
                x=skew_df["Feature"], y=skew_df["Skew"],
                marker_color=bar_colors,
                text=[f"{v:+.2f}" for v in skew_df["Skew"]],
                textposition="outside",
                textfont=dict(size=9),
            ))
            sk_fig.update_layout(
                **CHART,
                title=dict(text="Skewness per Feature (top 20)", font=dict(color="#e8edf4", size=13)),
                xaxis={**AXIS, "tickangle": -30},
                yaxis={**AXIS, "title": "Skew coefficient"},
                height=360,
            )
            charts.append(html.Div("Skewness (|s|>1 = high, 0.5–1 = moderate)", className="sub-section-label"))
            charts.append(dcc.Graph(figure=sk_fig, config={"displayModeBar": False}))

    # ── Outliers IQR bar ────────────────────────────────────────
    if num_cols:
        outlier_data = []
        for col in num_cols:
            col_data = df[col].dropna().values
            q1, q3 = np.percentile(col_data, 25), np.percentile(col_data, 75)
            iqr = q3 - q1
            cnt = int(((col_data < q1 - 1.5 * iqr) | (col_data > q3 + 1.5 * iqr)).sum())
            if cnt > 0:
                outlier_data.append({"Feature": col, "Count": cnt, "Pct": round(cnt / len(col_data) * 100, 1)})

        if outlier_data:
            out_df = pd.DataFrame(outlier_data).sort_values("Count", ascending=False).head(20)
            out_fig = go.Figure(go.Bar(
                x=out_df["Feature"], y=out_df["Count"],
                marker_color="#ff9d00",
                text=[f"{p}%" for p in out_df["Pct"]],
                textposition="outside",
                textfont=dict(size=9, color="#8b95a8"),
            ))
            out_fig.update_layout(
                **CHART,
                title=dict(text="Outlier Count per Feature (IQR method, top 20)", font=dict(color="#e8edf4", size=13)),
                xaxis={**AXIS, "tickangle": -30},
                yaxis={**AXIS, "title": "Outlier count"},
                height=360,
            )
            charts.append(html.Div("Outliers (IQR method)", className="sub-section-label"))
            charts.append(dcc.Graph(figure=out_fig, config={"displayModeBar": False}))
        else:
            charts.append(html.Div("✓ No outliers detected (IQR method).", className="quality-ok"))

    # ── Class balance ────────────────────────────────────────────
    if target and target in df.columns:
        vc = df[target].value_counts().reset_index()
        vc.columns = ["Class", "Count"]
        vc["Pct"] = (vc["Count"] / n * 100).round(1)
        imbalance = round(vc["Count"].max() / vc["Count"].min(), 2) if len(vc) > 1 else 1.0
        imb_class = "alert" if imbalance > 3 else ("warn" if imbalance > 1.5 else "good")

        pie_fig = px.pie(
            vc, names="Class", values="Count",
            color_discrete_sequence=COLORS,
            hole=0.4,
        )
        pie_fig.update_traces(
            texttemplate="%{label}<br>%{percent:.1%}",
            textfont_size=11,
        )
        pie_fig.update_layout(
            **CHART,
            title=dict(text=f"Class Balance — {target}  (imbalance ratio: {imbalance}x)",
                       font=dict(color="#e8edf4", size=13)),
            legend=dict(font=dict(color="#e8edf4", size=10), bgcolor="rgba(0,0,0,0)"),
            height=360,
            annotations=[dict(
                text=f"{imbalance}x",
                x=0.5, y=0.5, showarrow=False,
                font=dict(size=18, color={"good": "#00ff88", "warn": "#ff9d00", "alert": "#ff4757"}[imb_class]),
            )],
        )
        charts.append(html.Div("Target Class Balance", className="sub-section-label"))
        charts.append(dcc.Graph(figure=pie_fig, config={"displayModeBar": False}))

    return html.Div(charts) if charts else html.Div("No data to analyse.", className="empty-msg")


# ── Master tab callback ───────────────────────────────────────────────────────

@callback(
    Output("audit-tab-content", "children"),
    Output("audit-card", "style"),
    Output("audit-no-data", "style"),
    Output("audit-header-info", "children"),
    Output("drop-dropdown", "options"),
    Output("drop-dropdown", "value"),
    Input("audit-tabs", "value"),
    Input("nn-state", "data"),
)
def render_tab(tab, state):
    df = server_store.get_df()
    if df is None:
        return "", {"display": "none"}, {"display": "block"}, "", [], []

    df_active, active_features, target, dropped = _active_df(state)
    if df_active is None:
        return html.Div("No dataset loaded.", className="empty-msg"), {}, {"display": "none"}, "", [], []

    header = html.Div([
        html.Span(f"Dataset: {len(df):,} rows × {len(df.columns)} cols", className="badge"),
        html.Span(f"Target: {target}", className="badge blue") if target else "",
        html.Span(f"{len(active_features)} active features", className="badge green"),
        html.Span(f"{len(dropped)} dropped", className="badge warn") if dropped else "",
    ], className="info-badges")

    features = state.get("features", []) if state else []
    drop_opts = [{"label": f, "value": f} for f in features]

    if tab == "overview":
        content = _render_overview(df_active, active_features, target)
    elif tab == "desc":
        content = _render_desc_stats(df_active, active_features)
    elif tab == "dist":
        content = _render_distributions_layout(df_active, active_features, target)
    elif tab == "corr":
        content = _render_correlations(df_active, active_features, target)
    elif tab == "quality":
        content = _render_quality(df_active, active_features, target)
    else:
        content = ""

    return content, {}, {"display": "none"}, header, drop_opts, dropped


# ── Drop variables callbacks ──────────────────────────────────────────────────

@callback(
    Output("nn-state", "data", allow_duplicate=True),
    Output("dropped-tags", "children"),
    Input("apply-drops-btn", "n_clicks"),
    State("drop-dropdown", "value"),
    State("nn-state", "data"),
    prevent_initial_call=True,
)
def apply_drops(_, dropped_vals, state):
    state = state or {}
    dropped = dropped_vals or []
    state["dropped"] = dropped
    tags = [html.Span(col, className="dropped-tag") for col in dropped] if dropped else [
        html.Span("No columns dropped", style={"color": "#8b95a8", "fontSize": "0.8rem"})
    ]
    return state, tags


@callback(
    Output("drop-dropdown", "value", allow_duplicate=True),
    Output("nn-state", "data", allow_duplicate=True),
    Output("dropped-tags", "children", allow_duplicate=True),
    Input("reset-drops-btn", "n_clicks"),
    State("nn-state", "data"),
    prevent_initial_call=True,
)
def reset_drops(_, state):
    state = state or {}
    state["dropped"] = []
    return [], state, [html.Span("No columns dropped", style={"color": "#8b95a8", "fontSize": "0.8rem"})]


@callback(
    Output("proceed-summary", "children"),
    Input("nn-state", "data"),
)
def update_proceed_summary(state):
    if not state:
        return ""
    target = state.get("target", "—")
    features = state.get("features", [])
    dropped = state.get("dropped", [])
    active = [f for f in features if f not in dropped]
    return html.Div([
        html.Span(f"Target: {target}", className="badge blue"),
        html.Span(f"{len(active)} features going to training", className="badge green"),
        html.Span(f"{len(dropped)} dropped", className="badge warn") if dropped else "",
    ], className="info-badges")


@callback(
    Output("p2-nav", "href"),
    Input("p2-proceed-btn", "n_clicks"),
    prevent_initial_call=True,
)
def go_to_train(_):
    return "/train"
