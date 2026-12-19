import streamlit as st, pandas as pd, networkx as nx
import plotly.graph_objects as go
from sklearn.metrics import precision_score, recall_score

st.set_page_config(page_title="Mule Network Detector", layout="wide")
st.warning("SYNTHETIC DATA / DEMO: no real accounts or transactions. "
           "A flag is a lead for human review, not proof of wrongdoing.")
st.title("Cross-Bank Mule Network Detection (FIN06)")

feat = pd.read_csv("scores.csv")
tx = pd.read_csv("transactions.csv")

th = st.sidebar.slider("Flag threshold", 0.05, 0.90, 0.30, 0.05)
st.sidebar.caption("Lower = catch more mules, but more false alarms.")
feat["flag"] = (feat.score >= th).astype(int)

prec = precision_score(feat.label, feat.flag, zero_division=0)
rec = recall_score(feat.label, feat.flag)
fp = int(((feat.flag == 1) & (feat.label == 0)).sum())
hubs = int(((feat.flag == 1) & (feat.type == "hub")).sum())

c1, c2, c3, c4 = st.columns(4)
c1.metric("Precision", f"{prec:.2f}")
c2.metric("Recall", f"{rec:.2f}")
c3.metric("False positives", fp)
c4.metric("Legit hubs flagged", hubs)

flagged = feat[feat.flag == 1].sort_values("score", ascending=False)
st.subheader(f"Flagged accounts ({len(flagged)})")
tbl = flagged[["acc", "bank", "score", "reasons"]].copy()
tbl["score"] = tbl.score.round(2)
st.dataframe(tbl, use_container_width=True, hide_index=True)

st.subheader("Money-flow graph")
if len(flagged) == 0:
    st.info("No accounts flagged at this threshold.")
else:
    sel = st.selectbox("Pick a flagged account", flagged.acc.tolist())
    nbrs = set(tx[tx.src == sel].dst) | set(tx[tx.dst == sel].src)
    nodes = nbrs | {sel}
    sub = tx[tx.src.isin(nodes) & tx.dst.isin(nodes)]
    edges = sub.groupby(["src", "dst"]).amount.sum().reset_index()

    G = nx.DiGraph()
    G.add_nodes_from(nodes)
    for _, e in edges.iterrows():
        G.add_edge(e.src, e.dst, amount=e.amount)
    pos = nx.spring_layout(G, seed=7)

    ex, ey = [], []
    for u, v in G.edges:
        ex += [pos[u][0], pos[v][0], None]
        ey += [pos[u][1], pos[v][1], None]
    fig = go.Figure(go.Scatter(x=ex, y=ey, mode="lines",
                               line=dict(width=1, color="#999"), hoverinfo="none"))

    info = feat.set_index("acc")
    colors, sizes, texts = [], [], []
    for n in G.nodes:
        r = info.loc[n]
        colors.append("red" if r.flag == 1 else ("orange" if r.type == "hub" else "seagreen"))
        sizes.append(22 if n == sel else 12)
        texts.append(f"{n} | {r.bank} | score {r.score:.2f}")
    fig.add_trace(go.Scatter(x=[pos[n][0] for n in G.nodes], y=[pos[n][1] for n in G.nodes],
                             mode="markers+text", text=list(G.nodes), textposition="top center",
                             hovertext=texts, hoverinfo="text",
                             marker=dict(size=sizes, color=colors)))
    fig.update_layout(showlegend=False, height=520,
                      xaxis=dict(visible=False), yaxis=dict(visible=False))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Red = flagged, orange = legit hub, green = normal. "
               "Why flagged: " + info.loc[sel].reasons)