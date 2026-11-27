import numpy as np
import pandas as pd
import networkx as nx
from scipy.cluster.hierarchy import linkage
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering, KMeans, DBSCAN
from sklearn.metrics import silhouette_score


REQUIRED_COLUMNS = ["source", "target", "relationship_type", "interaction_count"]


def generate_synthetic_data(entity_count=40, record_count=268, seed=42):
    rng = np.random.default_rng(seed)
    names = [
        "Aarav Sharma", "Meera Kapoor", "Kabir Sethi", "Ishita Rao", "Vivaan Malhotra",
        "Ananya Iyer", "Rohan Batra", "Tara Joshi", "Aditya Nair", "Sara Khan",
        "Dev Patel", "Naina Gill", "Arjun Mehta", "Kavya Singh", "Yash Arora",
        "Pooja Verma", "Neil Chopra", "Riya Das", "Mohan Gupta", "Diya Sen",
        "Vihaan Jain", "Aisha Mirza", "Kunal Roy", "Neha Bose", "Aryan Kapoor",
        "Saanvi Menon", "Rahul Saxena", "Avni Shah", "Harsh Tandon", "Maya Dutta",
        "Siddharth Rao", "Jiya Mittal", "Laksh Bajaj", "Prisha Kumar", "Dhruv Agarwal",
        "Aditi Kaur", "Reyansh Paul", "Shreya Reddy", "Nikhil Bansal", "Mira Chawla",
    ]
    entities = [f"F{index:01d}" for index in range(1, entity_count + 1)]
    communities = np.arange(entity_count) // max(1, entity_count // 4)
    rows = []
    relationship_mix = np.array(["communication"] * 62 + ["association"] * 38)

    for _ in range(record_count):
        left = int(rng.integers(entity_count))
        if rng.random() < 0.78:
            candidates = np.where(communities == communities[left])[0]
        else:
            candidates = np.where(communities != communities[left])[0]
        right = int(rng.choice(candidates))
        if left == right:
            right = int(rng.choice([i for i in range(entity_count) if i != left]))
        relationship_type = str(rng.choice(relationship_mix))
        if relationship_type == "communication":
            interaction_count = int(rng.integers(2, 18))
        else:
            interaction_count = int(rng.integers(1, 8))
        rows.append({
            "source": entities[min(left, right)],
            "target": entities[max(left, right)],
            "relationship_type": relationship_type,
            "interaction_count": interaction_count,
        })
    if entity_count > len(names):
        names = names + [f"Fictional Entity {index}" for index in range(len(names) + 1, entity_count + 1)]
    return pd.DataFrame(rows)


def clean_events(events):
    if not isinstance(events, pd.DataFrame):
        raise ValueError("Events must be a table.")
    missing = [column for column in REQUIRED_COLUMNS if column not in events.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    cleaned = events.copy()
    for column in ("source", "target"):
        cleaned[column] = cleaned[column].astype("string").str.strip()
    cleaned = cleaned.dropna(subset=["source", "target"])
    cleaned = cleaned[(cleaned["source"] != "") & (cleaned["target"] != "")]
    cleaned = cleaned[cleaned["source"] != cleaned["target"]].copy()
    cleaned["relationship_type"] = cleaned["relationship_type"].fillna("unknown").astype("string").str.lower().str.strip()
    cleaned["interaction_count"] = pd.to_numeric(cleaned["interaction_count"], errors="coerce").fillna(0)
    cleaned["interaction_count"] = cleaned["interaction_count"].clip(lower=0)
    return cleaned


def build_analysis(events, cluster_count=4, seed=42):
    cleaned = clean_events(events)
    if cleaned.empty:
        raise ValueError("No valid relationship records remain after cleaning.")

    graph = nx.Graph()
    for row in cleaned.itertuples(index=False):
        source = str(row.source)
        target = str(row.target)
        weight = float(row.interaction_count)
        if graph.has_edge(source, target):
            graph[source][target]["weight"] += weight
        else:
            graph.add_edge(source, target, weight=weight)

    entities = sorted(set(cleaned["source"].tolist() + cleaned["target"].tolist()))
    graph.add_nodes_from(entities)

    communication = cleaned[cleaned["relationship_type"] == "communication"]
    association = cleaned[cleaned["relationship_type"] == "association"]

    def aggregate(frame):
        source = frame.groupby("source", dropna=False)["interaction_count"].agg(["sum", "count"])
        target = frame.groupby("target", dropna=False)["interaction_count"].agg(["sum", "count"])
        source.index.name = "entity"
        target.index.name = "entity"
        combined = source.add(target, fill_value=0).fillna(0)
        return combined

    comm = aggregate(communication)
    assoc = aggregate(association)
    feature_frame = pd.DataFrame(index=entities)
    feature_frame.index.name = "entity"
    feature_frame["communication_frequency"] = comm["sum"].reindex(entities, fill_value=0)
    feature_frame["communication_event_count"] = comm["count"].reindex(entities, fill_value=0)
    feature_frame["association_strength"] = assoc["sum"].reindex(entities, fill_value=0)
    feature_frame["association_event_count"] = assoc["count"].reindex(entities, fill_value=0)
    feature_frame["unique_contacts"] = pd.Series(dict(graph.degree()), dtype=float).reindex(entities, fill_value=0)
    feature_frame["total_interaction_strength"] = pd.Series(
        {entity: sum(data["weight"] for _, _, data in graph.edges(entity, data=True)) for entity in entities},
        dtype=float,
    ).reindex(entities, fill_value=0)
    feature_frame["network_degree"] = pd.Series(dict(graph.degree()), dtype=float).reindex(entities, fill_value=0)
    feature_frame["weighted_degree"] = pd.Series(dict(graph.degree(weight="weight")), dtype=float).reindex(entities, fill_value=0)
    feature_frame["betweenness_centrality"] = pd.Series(nx.betweenness_centrality(graph, weight="weight"), dtype=float).reindex(entities, fill_value=0)
    feature_frame["closeness_centrality"] = pd.Series(nx.closeness_centrality(graph), dtype=float).reindex(entities, fill_value=0)
    feature_frame = feature_frame.fillna(0)

    cluster_count = max(2, min(int(cluster_count), len(feature_frame) - 1))
    scaler = StandardScaler()
    scaled = scaler.fit_transform(feature_frame)
    model = AgglomerativeClustering(n_clusters=cluster_count, linkage="ward", metric="euclidean")
    labels = model.fit_predict(scaled)
    silhouette = silhouette_score(scaled, labels) if len(set(labels)) > 1 else None

    kmeans_labels = None
    kmeans_score = None
    if len(feature_frame) > cluster_count:
        kmeans = KMeans(n_clusters=cluster_count, random_state=seed, n_init=10)
        kmeans_labels = kmeans.fit_predict(scaled)
        kmeans_score = silhouette_score(scaled, kmeans_labels)

    dbscan = DBSCAN(eps=1.35, min_samples=3)
    dbscan_labels = dbscan.fit_predict(scaled)

    linkage_matrix = linkage(scaled, method="ward")
    output = feature_frame.reset_index()
    output["cluster"] = labels
    output["kmeans_cluster"] = kmeans_labels
    output["dbscan_cluster"] = dbscan_labels

    summary = {
        "entity_count": len(feature_frame),
        "record_count": len(cleaned),
        "unique_links": graph.number_of_edges(),
        "density": nx.density(graph),
        "component_count": nx.number_connected_components(graph),
        "cluster_count": cluster_count,
        "ward_silhouette": silhouette,
        "kmeans_silhouette": kmeans_score,
        "cluster_sizes": pd.Series(labels).value_counts().sort_index().to_dict(),
    }
    return output, cleaned, graph, scaled, linkage_matrix, summary
