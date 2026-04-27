import dash
from dash import dcc, html, Input, Output, callback

import server_store  # noqa

app = dash.Dash(
    __name__,
    use_pages=True,
    suppress_callback_exceptions=True,
    title="NN Training Studio",
)

_sidebar = html.Div([
    html.Div([
        html.Div("NN", className="logo-icon"),
        html.Div([
            html.Div("Neural Network", className="logo-title"),
            html.Div("Training Studio", className="logo-sub"),
        ]),
    ], className="sidebar-logo"),
    html.Nav([
        dcc.Link(
            html.Div([html.Span("01 /", className="step"), " Upload Data"]),
            href="/", id="nav-1", className="nav-link",
        ),
        dcc.Link(
            html.Div([html.Span("02 /", className="step"), " Data Audit"]),
            href="/audit", id="nav-2", className="nav-link",
        ),
        dcc.Link(
            html.Div([html.Span("03 /", className="step"), " Train Model"]),
            href="/train", id="nav-3", className="nav-link",
        ),
    ], className="sidebar-nav"),
    html.Div([
        html.Div("NN Training Studio", className="sidebar-footer-text"),
        html.Div("Colab GPU Edition", className="sidebar-footer-sub"),
    ], className="sidebar-footer"),
], className="sidebar")

app.layout = html.Div([
    dcc.Location(id="url"),
    dcc.Store(id="nn-state", storage_type="session", data={
        "target": None,
        "features": [],
        "dropped": [],
        "api_url": "",
    }),
    _sidebar,
    html.Div(dash.page_container, className="page-content"),
], className="app-shell")


@callback(
    Output("nav-1", "className"),
    Output("nav-2", "className"),
    Output("nav-3", "className"),
    Input("url", "pathname"),
)
def highlight_nav(path):
    base, active = "nav-link", "nav-link active"
    return (
        active if path == "/" else base,
        active if path == "/audit" else base,
        active if path == "/train" else base,
    )


if __name__ == "__main__":
    app.run(debug=False, port=8060)
