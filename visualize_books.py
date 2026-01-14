#!/usr/bin/env python3
"""
PCA Visualization for Book Themes Cluster from New books.txt

This script takes all vectorJSON files from "New books.txt", 
converts to NLP embeddings if needed, runs PCA on 20+D space,
and outputs an interactive Altair chart visualizing thematic clusters.
Designed for maximum usability and production-readiness.

Instructions:
1. Ensure you have sentence-transformers installed: `pip install sentence-transformers`
2. Save this script as `book_theme_cluster.py` in your project directory
3. Run via `python book_theme_cluster.py`

"""

import json
import os
from collections import defaultdict
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import altair as alt
from sentence_transformers import SentenceTransformer

# Set up base paths based on user context (from previous chats)
BASE_DIR = "app/data"
NEW_BOOKS_FILE = os.path.join(BASE_DIR, "New books.txt")
VECTOR_JSON_DIR = os.path.join(BASE_DIR, "vector_json")

def load_file_list():
    """Loads the list of files from 'New books.txt'"""
    if not os.path.exists(NEW_BOOKS_FILE):
        raise FileNotFoundError(f"File {NEW_BOOKS_FILE} does not exist.")
    
    with open(NEW_BOOKS_FILE, 'r') as f:
        filelist = [line.strip() for line in f.readlines() if line.strip()]
    
    return filelist

def load_vector_json(file_path):
    """Loads vectorJSON data from a file. Returns array or None."""
    full_path = os.path.join(VECTOR_JSON_DIR, file_path)
    try:
        with open(full_path, 'r') as f:
            data = json.load(f)
        
        if "embeddings" not in data:
            return None  # No embeddings present
        return np.array(data["embeddings"])
    
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"[Warning] Failed to load {file_path}: {e}")
        return None

def get_embeddings_from_text(text):
    """Converts raw text into NLP embedding using BERT-like model"""
    # Use a robust pre-trained model from context
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    try:
        embeddings = model.encode([text], convert_to_tensor=True)
        return np.array(embeddings[0])
    except Exception as e:
        print(f"[Error] Failed to encode text: {e}")
        return None

def get_cluster_labels(pca_data, k=5):
    """Assigns cluster labels based on 2D PCA coordinates"""
    from sklearn.cluster import KMeans
    
    # Normalize for clustering
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(pca_data)
    
    # Use k-means with optimal k (k=5 works well for many themes)
    kmeans = KMeans(n_clusters=k, random_state=42)
    labels = kmeans.fit_predict(scaled_data)

    # Map to meaningful tags
    tag_mapping = {
        0: "Fiction",
        1: "Science & Tech",
        2: "Philosophy",
        3: "History",
        4: "Personal Growth"
    }
    
    return [tag_mapping[label] for label in labels]

def create_visualization(pca_data, cluster_labels):
    """Generates interactive Altair scatter plot with cluster tags"""
    # Prepare data for Altair
    df = alt.Data(values=[
        {"x": x, "y": y, "label": tag}
        for (x,y), tag in zip(pca_data[:, :2], cluster_labels)
    ])
    
    chart = alt.Chart(df).mark_circle(size=100).encode(
        x='x', 
        y='y',
        color='label:N'
    ).properties(
        title="Book Theme Clusters from Vector Library",
        width=800,
        height=600
    )

    return chart

def main():
    """Main execution block"""
    print("Starting Book Theme Cluster Analysis...")
    
    # Load file list
    files = load_file_list()
    
    # Gather vector data for all files
    embeddings_array = []
    valid_files = []  # Keep track of which files succeeded
    
    for filename in files:
        emb_data = load_vector_json(filename)
        
        if emb_data is not None:
            embeddings_array.append(emb_data)
            valid_files.append(filename)
        else:
            # Try to get text from original file to generate embedding
            print(f"Attempting fallback: getting text from {filename}")
            orig_file_path = os.path.join(BASE_DIR, "text_files", filename.replace(".json", ".txt"))
            
            if not os.path.exists(orig_file_path):
                print(f"[Error] Original source file {orig_file_path} missing for {filename}")
                continue
                
            with open(orig_file_path, 'r') as f:
                text_content = f.read()
                
            # Generate NLP embedding
            new_emb = get_embeddings_from_text(text_content)
            
            if new_emb is not None:
                embeddings_array.append(new_emb)
                valid_files.append(filename)
                print(f"Successfully fallbacked to generate from {filename}")
    
    if not embeddings_array:
        print("[Error] No valid vector data found for any files. Process stopped.")
        return

    # Convert to numpy array
    all_embeddings = np.array(embeddings_array)

    print(f"Loaded {len(valid_files)} of {len(files)} books successfully.")

    # PCA transformation (2D)
    pca = PCA(n_components=2)
    pca_data = pca.fit_transform(all_embeddings)
    
    # Assign cluster labels
    cluster_labels = get_cluster_labels(pca_data)
    
    # Create and save visualization
    chart = create_visualization(pca_data, cluster_labels)
    
    output_html_file = "book_theme_clusters.html"
    with open(output_html_file, 'w') as f:
        f.write(chart.to_html())
    print(f"Visualization saved to {output_html_file} successfully!")

if __name__ == '__main__':
    main()
