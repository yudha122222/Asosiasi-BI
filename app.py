# app.py
import dash
from dash import dcc, html, Input, Output, State, callback_context
import dash_bootstrap_components as dbc
import plotly.express as px
import pandas as pd
import networkx as nx
import plotly.graph_objects as go

from modules.preprocess import load_data, clean_and_prepare
from modules.apriori_module import apriori_mine, generate_rules as apriori_rules
from modules.fpgrowth_module import fpgrowth_mine, generate_rules as fpgrowth_rules
from modules.recommender import top_n_pairs, suggest_bundle_for

# ---------- Konfigurasi ----------
DATA_PATH = "data/transactions.csv"

app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
server = app.server

# ---------- Load & preprocess awal ----------
try:
    raw_df = load_data(DATA_PATH)
    df, transactions, grouped = clean_and_prepare(raw_df)
except Exception as e:
    raw_df = pd.DataFrame()
    df = pd.DataFrame()
    transactions = []
    grouped = pd.DataFrame()
    print("Gagal load data:", e)

# ---------- Layout ----------
sidebar = html.Div([
    html.H2("Dashboard Menu"),
    html.Div("Dashboard", className="sidebar-item", id="menu-dashboard"),
    html.Div("Analisis", className="sidebar-item", id="menu-analysis"),
    html.Div("Rekomendasi", className="sidebar-item", id="menu-recommend"),
], id="sidebar")

content = html.Div(id="page-content", style={"padding": "20px"})

app.layout = dbc.Container([
    
    dcc.Store(id='store-transactions'),

    dbc.Row([
        dbc.Col(sidebar, width=2),
        dbc.Col(content, width=10)
    ], className="g-0")
], fluid=True)

# ---------- Callbacks navigation ----------
@app.callback(
    Output("page-content", "children"),
    Input("menu-dashboard", "n_clicks"),
    Input("menu-analysis", "n_clicks"),
    Input("menu-recommend", "n_clicks"),
)
def render_page(n1, n2, n3):
    ctx = callback_context
    if not ctx.triggered:
        page = "dashboard"
    else:
        id_ = ctx.triggered[0]['prop_id'].split('.')[0]
        if id_ == "menu-analysis":
            page = "analysis"
        elif id_ == "menu-recommend":
            page = "recommend"
        else:
            page = "dashboard"

    if page == "dashboard":
        return dashboard_layout()
    elif page == "analysis":
        return analysis_layout()
    else:
        return recommend_layout()

@app.callback(Output("dataset-info", "children"), Input("page-content", "children"))
def update_dataset_info(_):
    if raw_df.empty:
        return "Belum ada dataset (letakkan data di data/transactions.csv)"
    else:
        return f"{len(raw_df)} baris | {raw_df['Item Purchased'].nunique()} produk unik | {raw_df['Customer Reference ID'].nunique()} customer"

# ---------- Page layouts ----------
def dashboard_layout():
    # Top selling
    top_items = df['Item Purchased'].value_counts().head(10).reset_index()
    top_items.columns = ['Item','Count']
    fig_top = px.bar(top_items, x='Item', y='Count', title='Top Selling Items')
    # time series transaksi per hari
    if not df.empty:
        ts = df.groupby(df['Date Purchase'].dt.date).size().reset_index(name='count')
        fig_ts = px.line(ts, x='Date Purchase', y='count', title='Transaksi per Hari')
    else:
        fig_ts = go.Figure()

    return html.Div([
        html.H2("Dashboard Utama"),
        dbc.Row([
            dbc.Col(dcc.Graph(figure=fig_top), width=6),
            dbc.Col(dcc.Graph(figure=fig_ts), width=6)
        ]),
        html.Hr(),
        html.H4("Statistik Singkat"),
        html.Ul([
            html.Li(f"Total transaksi (approx): {len(grouped)}"),
            html.Li(f"Total baris: {len(df)}"),
            html.Li(f"Rata-rata rating: {df['Review Rating'].mean() if 'Review Rating' in df.columns else 'N/A'}")
        ]),
        html.Hr(),
        html.H4("Insight Otomatis (Contoh sederhana)"),
        html.Ul(id='auto-insights', children=generate_insights())
    ])

def generate_insights():
    insights = []
    if df.empty:
        return ["Dataset kosong"]
    # example: top pair co-occurrence
    pairs = df.groupby('TransactionID')['Item Purchased'].apply(lambda x: list(x)).reset_index()
    # naive frequency of item pairs
    from itertools import combinations
    from collections import Counter
    c = Counter()
    for items in pairs['Item Purchased']:
        for a,b in combinations(sorted(set(items)),2):
            c[(a,b)] += 1
    common = c.most_common(3)
    for (a,b),cnt in common:
        insights.append(html.Li(f"Produk '{a}' sering dibeli bersama '{b}' — muncul {cnt} kali"))
    return insights

def analysis_layout():
    return html.Div([
        html.H2("Analisis Association"),
        dcc.Tabs([
            dcc.Tab(label='Apriori', children=[
                html.Br(),
                html.Div([
                    html.Label("Min Support"),
                    dcc.Input(id='apriori-support', type='number', value=0.01, step=0.01),
                    html.Label("Min Confidence"),
                    dcc.Input(id='apriori-confidence', type='number', value=0.3, step=0.05),
                    html.Button("Generate Apriori", id='btn-apriori', n_clicks=0),
                ]),
                html.Hr(),
                html.Div(id='apriori-results'),
            ]),
            dcc.Tab(label='FP-Growth', children=[
                html.Br(),
                html.Div([
                    html.Label("Min Support"),
                    dcc.Input(id='fpgrowth-support', type='number', value=0.01, step=0.01),
                    html.Label("Min Confidence"),
                    dcc.Input(id='fpgrowth-confidence', type='number', value=0.3, step=0.05),
                    html.Button("Generate FP-Growth", id='btn-fpgrowth', n_clicks=0),
                ]),
                html.Hr(),
                html.Div(id='fpgrowth-results'),
            ])
        ])
    ])

def recommend_layout():
    return html.Div([
        html.H2("Rekomendasi Bundling"),
        html.Div([
            html.Label("Cari rekomendasi berdasarkan produk:"),
            dcc.Input(id='recommend-item', type='text', placeholder='Masukkan nama produk'),
            html.Button("Cari", id='btn-recommend', n_clicks=0)
        ]),
        html.Hr(),
        html.Div(id='recommend-results')
    ])

# ---------- Callbacks untuk mining ----------
@app.callback(
    Output('apriori-results', 'children'),
    Input('btn-apriori', 'n_clicks'),
    State('store-transactions', 'data'),
    State('apriori-support', 'value'),
    State('apriori-confidence', 'value'),
)
def run_apriori(nclicks, min_s, min_c, transactions):
    if nclicks is None or nclicks == 0:
        return "Tekan 'Generate Apriori' untuk mulai."

    if transactions is None or len(transactions) == 0:
        return "Dataset belum terisi atau transactions kosong."

    min_s = max(0.001, float(min_s) if min_s else 0.01)
    min_c = float(min_c) if min_c else 0.3

    freq_itemsets, onehot = apriori_mine(transactions, min_support=min_s)
    rules = apriori_rules(freq_itemsets, metric="confidence", min_threshold=min_c)

    if rules.empty:
        return "Tidak ada rules ditemukan dengan parameter ini."

    top = top_n_pairs(rules, n=20)
    table = dbc.Table.from_dataframe(top, striped=True, bordered=True, hover=True)
    graph_fig = create_rules_network(rules.head(20))

    return html.Div([
        html.H4("Frequent itemsets (top 10)"),
        dcc.Graph(figure=px.bar(freq_itemsets.sort_values('support', ascending=False).head(10),
                                x='itemsets', y='support')),
        html.H4("Rules teratas"),
        table,
        html.H4("Visualisasi network rules"),
        dcc.Graph(figure=graph_fig)
    ])



@app.callback(
    Output('fpgrowth-results', 'children'),
    Input('btn-fpgrowth', 'n_clicks'),
    State('fpgrowth-support', 'value'),
    State('fpgrowth-confidence', 'value'),
    State('store-transactions', 'data')
)
def run_fpgrowth(nclicks, min_s, min_c, transactions):
    if nclicks is None or nclicks == 0:
        return "Tekan 'Generate FP-Growth' untuk mulai."
    if not transactions:
        return "Dataset belum terisi atau transactions kosong."
    min_s = max(0.001, float(min_s) if min_s else 0.01)
    min_c = float(min_c) if min_c else 0.3
    freq_itemsets, onehot = fpgrowth_mine(transactions, min_support=min_s)
    rules = fpgrowth_rules(freq_itemsets, metric="confidence", min_threshold=min_c)
    if rules.empty:
        return "Tidak ada rules ditemukan dengan parameter ini."
    top = top_n_pairs(rules, n=20)
    table = dbc.Table.from_dataframe(top, striped=True, bordered=True, hover=True)
    graph_fig = create_rules_network(rules.head(20))
    return html.Div([
        html.H4("Frequent itemsets (contoh top 10)"),
        dcc.Graph(figure=px.bar(freq_itemsets.sort_values('support', ascending=False).head(10), x='itemsets', y='support')),
        html.H4("Rules teratas"),
        table,
        html.H4("Visualisasi network rules"),
        dcc.Graph(figure=graph_fig)
    ])

@app.callback(
    Output('recommend-results', 'children'),
    Input('btn-recommend', 'n_clicks'),
    State('store-transactions', 'data')
)

def run_recommend(nclicks, item, transactions):
    if nclicks is None or nclicks == 0:
        return "Masukkan produk lalu tekan Cari"

    if transactions is None:
        return "Dataset belum terisi."

    freq_itemsets, _ = fpgrowth_mine(transactions, min_support=0.01)
    rules = fpgrowth_rules(freq_itemsets, metric="confidence", min_threshold=0.25)
    suggestions = suggest_bundle_for(item, rules, top_k=5)

    if not suggestions:
        return f"Tidak ditemukan rekomendasi untuk '{item}'"

    rows = [
        html.Li(f"{', '.join(s['consequents'])} "
                f"(support={s['support']:.3f}, conf={s['confidence']:.2f}, lift={s['lift']:.2f})")
        for s in suggestions
    ]

    return html.Ul(rows)


# ---------- helper for network visualization ----------
def create_rules_network(rules_df):
    # rules_df expected with columns antecedents, consequents
    G = nx.DiGraph()
    for _, row in rules_df.iterrows():
        a = tuple(sorted(list(row['antecedents']))) if isinstance(row['antecedents'], set) else tuple(row['antecedents'])
        b = tuple(sorted(list(row['consequents']))) if isinstance(row['consequents'], set) else tuple(row['consequents'])
        a_label = ','.join(a) if isinstance(a, tuple) else str(a)
        b_label = ','.join(b) if isinstance(b, tuple) else str(b)
        G.add_node(a_label)
        G.add_node(b_label)
        G.add_edge(a_label, b_label, weight=row.get('lift', 1))

    pos = nx.spring_layout(G, seed=42)
    edge_x = []
    edge_y = []
    for edge in G.edges():
        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]
        edge_x += [x0, x1, None]
        edge_y += [y0, y1, None]

    edge_trace = go.Scatter(x=edge_x, y=edge_y, line=dict(width=1), hoverinfo='none', mode='lines')

    node_x = []
    node_y = []
    node_text = []
    for node in G.nodes():
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)
        node_text.append(node)

    node_trace = go.Scatter(
        x=node_x, y=node_y, mode='markers+text', text=node_text, textposition="bottom center",
        marker=dict(size=20, line_width=2)
    )

    fig = go.Figure(data=[edge_trace, node_trace],
                    layout=go.Layout(showlegend=False, hovermode='closest'))
    return fig

# ---------- Run server ----------
if __name__ == "__main__":
    app.run(debug=True, port=8050)

