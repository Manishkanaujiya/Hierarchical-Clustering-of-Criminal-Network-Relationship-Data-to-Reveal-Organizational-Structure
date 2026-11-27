import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import networkx as nx
from scipy.cluster.hierarchy import dendrogram

from network_analysis import build_analysis, generate_synthetic_data


st.set_page_config(
    page_title="Hierarchical Clustering of Criminal Network Relationship Data",
    page_icon="◈",
    layout="wide",
)

st.markdown("""
<style>
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #eef2ff 0%, #f8fafc 48%, #ecfeff 100%);
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #172554 0%, #312e81 55%, #4c1d95 100%);
}
[data-testid="stSidebar"] * { color: #f8fafc; }
.block-container { padding-top: 1.25rem; }
h1, h2, h3, h4 {
    color: #0f172a !important;
}
[data-testid="stCaptionContainer"] {
    color: #475569 !important;
}
[data-testid="stMarkdownContainer"] p {
    color: #334155;
}
.notice, .notice strong {
    color: #312e81 !important;
}
.metric-card div {
    color: #0f172a !important;
}
.metric-card {
    background: linear-gradient(145deg, #ffffff 0%, #f8fafc 100%);
    border: 1px solid #c7d2fe;
    border-radius: 14px;
    padding: 16px;
    box-shadow: 0 8px 20px rgba(79,70,229,.08);
}
.notice {
    border: 1px solid #bfdbfe;
    border-left: 5px solid #4f46e5;
    background: linear-gradient(90deg, #eef2ff, #eff6ff);
    padding: 13px 16px;
    border-radius: 10px;
    color: #312e81;
}
.sidebar-divider { height: 1px; background: rgba(224,231,255,.35); margin: 16px 0; }
.stTabs [data-baseweb="tab-list"] { gap: 8px; }
.stTabs [data-baseweb="tab"] {
    background: rgba(255,255,255,.72);
    border: 1px solid #e2e8f0;
    border-radius: 9px 9px 4px 4px;
    padding: 8px 14px;
    color: #475569;
}
.stTabs [aria-selected="true"] {
    background: #4f46e5;
    border-color: #4f46e5;
    color: #ffffff;
}
</style>
""", unsafe_allow_html=True)

st.sidebar.title("◈ Project Workspace")
st.sidebar.caption("Hierarchical network analysis")

st.sidebar.subheader("Data source")
source = st.sidebar.radio("Choose data", ["Synthetic demo", "Upload CSV"], horizontal=False)
seed = st.sidebar.number_input("Random seed", min_value=0, max_value=9999, value=42, step=1)
cluster_count = st.sidebar.slider("Cluster count", min_value=2, max_value=8, value=4)
st.sidebar.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)
st.sidebar.caption("Exploration mode: Ward linkage")

if source == "Synthetic demo":
    entity_count = st.sidebar.slider("Entities", 20, 80, 40)
    record_count = st.sidebar.slider("Relationship records", 50, 1000, 268)
    events = generate_synthetic_data(entity_count, record_count, seed)
else:
    uploaded = st.sidebar.file_uploader("Upload relationship CSV", type=["csv"])
    if uploaded is None:
        st.info("Upload a CSV containing source, target, relationship_type, and interaction_count.")
        st.stop()
    events = pd.read_csv(uploaded)

try:
    features, cleaned, graph, scaled, linkage_matrix, summary = build_analysis(events, cluster_count, seed)
except Exception as exc:
    st.error(str(exc))
    st.stop()

st.title("Hierarchical Clustering of Criminal Network Relationship Data")
st.caption("Exploring organizational structure through relationship patterns")
st.markdown('<div class="notice"><strong>Responsible-use notice:</strong> Results describe measured similarity only. They do not establish criminal conduct, membership, intent, leadership, or guilt.</div>', unsafe_allow_html=True)

metric_columns = st.columns(5)
metrics = [
    ("Entities", summary["entity_count"]),
    ("Records", summary["record_count"]),
    ("Unique links", summary["unique_links"]),
    ("Components", summary["component_count"]),
    ("Ward silhouette", f"{summary['ward_silhouette']:.3f}" if summary["ward_silhouette"] is not None else "N/A"),
]
accent_colors = ["#4f46e5", "#0891b2", "#7c3aed", "#ea580c", "#059669"]
for index, (column, (label, value)) in enumerate(zip(metric_columns, metrics)):
    column.markdown(
        f'<div class="metric-card">'
        f'<div style="color:{accent_colors[index]};font-size:12px;font-weight:700;text-transform:uppercase">{label}</div>'
        f'<div style="color:#0f172a;font-size:26px;font-weight:800;margin-top:4px">{value}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

tabs = st.tabs(["Overview", "Network", "Dendrogram", "Entity profiles", "Data quality", "Method"])

with tabs[0]:
    overview_left, overview_right = st.columns([1.15, 1])
    with overview_left:
        st.subheader("Cluster composition")
        cluster_profile = features.groupby("cluster").agg(
            Entities=("entity", "count"),
            AvgCommunication=("communication_frequency", "mean"),
            AvgAssociation=("association_strength", "mean"),
            AvgWeightedDegree=("weighted_degree", "mean"),
            AvgBetweenness=("betweenness_centrality", "mean"),
        ).round(2).reset_index()
        st.dataframe(cluster_profile, use_container_width=True, height=280)
    with overview_right:
        st.subheader("Model comparison")
        methods = ["Ward", "K-Means"]
        scores = [
            summary["ward_silhouette"] or 0,
            summary["kmeans_silhouette"] or 0,
        ]
        fig_comparison = go.Figure(go.Bar(
            x=methods,
            y=scores,
            text=[f"{score:.3f}" for score in scores],
            textposition="outside",
            marker=dict(
                color=["#4f46e5", "#14b8a6"],
                line=dict(color=["#3730a3", "#0f766e"], width=1),
            ),
        ))
        fig_comparison.update_layout(
            height=280,
            yaxis=dict(range=[-0.05, max(0.35, max(scores) + 0.08)], title="Silhouette score"),
            margin=dict(l=35, r=20, t=20, b=35),
            plot_bgcolor="white",
        )
        st.plotly_chart(fig_comparison, use_container_width=True)

with tabs[1]:
    left, right = st.columns([3, 1])
    with left:
        pos = nx.spring_layout(graph, seed=seed, k=0.42)
        palette = ["#4f46e5", "#f43f5e", "#10b981", "#f59e0b", "#06b6d4", "#8b5cf6", "#ec4899", "#84cc16"]
        edge_x, edge_y = [], []
        edge_width = []
        max_edge_weight = max((data["weight"] for *_, data in graph.edges(data=True)), default=1)
        for source_node, target_node, edge_data in graph.edges(data=True):
            x0, y0 = pos[source_node]
            x1, y1 = pos[target_node]
            edge_x += [x0, x1, None]
            edge_y += [y0, y1, None]
            edge_width.append(0.5 + 2.5 * edge_data["weight"] / max_edge_weight)
        edge_trace = go.Scatter(
            x=edge_x, y=edge_y, mode="lines",
            line=dict(width=0.7, color="#a5b4fc"), hoverinfo="none",
        )
        fictional_names = [
            "Aarav Sharma", "Meera Kapoor", "Kabir Sethi", "Ishita Rao", "Vivaan Malhotra",
            "Ananya Iyer", "Rohan Batra", "Tara Joshi", "Aditya Nair", "Sara Khan",
            "Dev Patel", "Naina Gill", "Arjun Mehta", "Kavya Singh", "Yash Arora",
            "Pooja Verma", "Neil Chopra", "Riya Das", "Mohan Gupta", "Diya Sen",
            "Vihaan Jain", "Aisha Mirza", "Kunal Roy", "Neha Bose", "Aryan Kapoor",
            "Saanvi Menon", "Rahul Saxena", "Avni Shah", "Harsh Tandon", "Maya Dutta",
            "Siddharth Rao", "Jiya Mittal", "Laksh Bajaj", "Prisha Kumar", "Dhruv Agarwal",
            "Aditi Kaur", "Reyansh Paul", "Shreya Reddy", "Nikhil Bansal", "Mira Chawla",
        ]
        node_x, node_y, node_text, node_color, node_size = [], [], [], [], []
        for _, row in features.iterrows():
            entity = row["entity"]
            entity_number = int(entity[1:])
            display_name = fictional_names[entity_number - 1] if entity_number <= len(fictional_names) else entity
            node_x.append(pos[entity][0])
            node_y.append(pos[entity][1])
            node_text.append(
                f"{display_name} ({entity})<br>Cluster {row['cluster']}<br>"
                f"Communication: {row['communication_frequency']:.1f}<br>"
                f"Association: {row['association_strength']:.1f}"
            )
            node_color.append(palette[int(row["cluster"]) % len(palette)])
            node_size.append(12 + 7 * (row["weighted_degree"] / max(features["weighted_degree"].max(), 1)))
        node_trace = go.Scatter(
            x=node_x, y=node_y, mode="markers+text", text=features["entity"],
            textposition="top center", hovertext=node_text, hoverinfo="text",
            marker=dict(size=node_size, color=node_color, line=dict(width=1, color="white")),
        )
        fig = go.Figure(
            data=[edge_trace, node_trace],
            layout=go.Layout(
                height=560, showlegend=False, margin=dict(l=10, r=10, t=20, b=10),
                plot_bgcolor="white", hovermode="closest",
                xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            ),
        )
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.subheader("Cluster sizes")
        cluster_sizes = features["cluster"].value_counts().sort_index()
        fig_sizes = go.Figure(go.Bar(
            x=[f"Cluster {i}" for i in cluster_sizes.index],
            y=cluster_sizes.values,
            marker_color=palette[:len(cluster_sizes)],
        ))
        fig_sizes.update_layout(height=270, margin=dict(l=20, r=20, t=20, b=20), plot_bgcolor="white")
        st.plotly_chart(fig_sizes, use_container_width=True)
        st.caption("Labels are descriptive and carry no rank or real-world authority.")

with tabs[2]:
    dendrogram_data = dendrogram(
        linkage_matrix,
        labels=features["entity"].tolist(),
        leaf_rotation=90,
        leaf_font_size=8,
        no_plot=True,
    )
    fig_dendrogram = go.Figure()
    color_map = ["#64748b", "#2563eb", "#16a34a", "#dc2626"]
    for xs, ys in zip(dendrogram_data["icoord"], dendrogram_data["dcoord"]):
        fig_dendrogram.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines",
            line=dict(width=1.5, color=color_map[len(fig_dendrogram.data) % len(color_map)]),
            hoverinfo="skip",
        ))
    tick_positions = dendrogram_data["leaves"]
    tick_labels = [features.iloc[int(i)]["entity"] for i in tick_positions]
    fig_dendrogram.update_layout(
        height=520, title="Ward-linkage dendrogram",
        xaxis=dict(tickvals=[10 + i * 10 for i in range(len(tick_labels))], ticktext=tick_labels, tickangle=-90),
        yaxis_title="Merge distance", plot_bgcolor="white", showlegend=False,
        margin=dict(l=40, r=20, t=50, b=110),
    )
    st.plotly_chart(fig_dendrogram, use_container_width=True)

with tabs[3]:
    st.subheader("Entity-level results")
    filter_left, filter_right = st.columns([1, 3])
    with filter_left:
        cluster_filter = st.multiselect(
            "Filter by cluster",
            options=sorted(features["cluster"].unique()),
            default=sorted(features["cluster"].unique()),
        )
    with filter_right:
        entity_search = st.text_input("Search entity", placeholder="Example: E01 or F01")

    filtered_features = features.copy()
    if cluster_filter:
        filtered_features = filtered_features[filtered_features["cluster"].isin(cluster_filter)]
    if entity_search.strip():
        search = entity_search.strip().lower()
        filtered_features = filtered_features[
            filtered_features["entity"].astype(str).str.lower().str.contains(search, regex=False)
        ]

    st.caption(f"Showing {len(filtered_features)} of {len(features)} entities")
    st.dataframe(filtered_features, use_container_width=True, height=420)
    csv = features.to_csv(index=False).encode("utf-8")
    download_left, download_right = st.columns(2)
    with download_left:
        st.download_button("Download filtered entities", filtered_features.to_csv(index=False).encode("utf-8"), "filtered_entities.csv", "text/csv")
    with download_right:
        st.download_button("Download all entity features", csv, "entity_features.csv", "text/csv")

with tabs[4]:
    data_left, data_right = st.columns(2)
    with data_left:
        st.subheader("Cleaned relationship records")
        st.dataframe(cleaned, use_container_width=True, height=420)
    with data_right:
        st.subheader("Quality summary")
        st.metric("Valid records", len(cleaned))
        st.metric("Removed records", len(events) - len(cleaned))
        st.metric("Graph density", f"{summary['density']:.3f}")
        st.metric("K-Means silhouette", f"{summary['kmeans_silhouette']:.3f}" if summary["kmeans_silhouette"] is not None else "N/A")

with tabs[5]:
    st.subheader("Method")
    st.markdown("""
    1. Clean source and target identifiers and normalize interaction weights.
    2. Aggregate communication and association features for each entity.
    3. Construct a weighted undirected NetworkX graph.
    4. Standardize all numeric features with `StandardScaler`.
    5. Fit Ward-linkage Agglomerative Hierarchical Clustering.
    6. Inspect the dendrogram and silhouette score.

    **Interpretation boundary:** A cluster indicates geometric similarity in the selected features; it is not evidence of leadership, membership, intent, or unlawful activity.
    """)

