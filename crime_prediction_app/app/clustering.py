#clustering.py
import numpy as np
from sklearn.cluster import KMeans

def cluster_hotspots(df, n_clusters=5):
    coords = df[['X','Y']].values
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    labels = kmeans.fit_predict(coords)
    df['Cluster'] = labels
    return df, kmeans
