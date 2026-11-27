# Relationship Structure Explorer

Professional Streamlit implementation of the hierarchical relationship-network analysis described in the submitted project report.

## Features

- Reproducible synthetic dataset
- CSV upload
- Data cleaning and entity-level feature engineering
- Weighted undirected network visualization
- Ward-linkage hierarchical clustering
- Interactive dendrogram
- Cluster and entity summaries
- K-Means and DBSCAN comparison
- CSV export
- Responsible-use messaging

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

CSV uploads must contain:

```text
source,target,relationship_type,interaction_count
E01,E02,communication,5
E01,E03,association,3
```
