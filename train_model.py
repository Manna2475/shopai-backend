import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import TruncatedSVD
from scipy.sparse import csr_matrix
import pickle
import gc

print("⏳ Starting Hybrid Model Training...")

# ==========================================
# 1. CONTENT-BASED MODEL (Memory Optimized)
# ==========================================
print("⏳ Loading text data for Content-Based filtering...")
# Using the correct columns from your Amazon dataset
df_content = pd.read_csv('ready_for_training.csv', usecols=['product_id', 'product_name', 'category', 'about_product'])

# Fill empty values to prevent crashes
df_content['category'] = df_content['category'].fillna('')
df_content['about_product'] = df_content['about_product'].fillna('')

# Create the 'tags' column on the fly AND boost the category to stop the "Fashion bias"
df_content['tags'] = df_content['product_name'] + " " + (df_content['category'] + " ") * 5 + df_content['about_product']

print("⚙️ Building TF-IDF Vectorizer...")
# max_features=5000 and dtype=float32 strictly limit memory usage under 512MB
tfidf = TfidfVectorizer(stop_words='english', max_features=5000, dtype=np.float32)
tfidf_matrix = tfidf.fit_transform(df_content['tags'])

print("⚙️ Training Nearest Neighbors...")
# NearestNeighbors uses a fraction of the RAM compared to a full Cosine Similarity matrix
content_model = NearestNeighbors(metric='cosine', algorithm='brute')
content_model.fit(tfidf_matrix)

print("💾 Saving Content Model...")
with open('content_model.pkl', 'wb') as f:
    pickle.dump({
        'model': content_model,
        'vectorizer': tfidf,
        'data': df_content[['product_id', 'product_name']]
    }, f)

# CRITICAL: Delete large variables and manually trigger garbage collection to free RAM
del df_content, tfidf_matrix, content_model, tfidf
gc.collect()


# ==========================================
# 2. COLLABORATIVE MODEL (Memory Optimized)
# ==========================================
print("⏳ Loading interaction data for Collaborative filtering...")
# Using product_id and category dtypes to dramatically reduce memory footprint
dtypes = {'user_id': 'category', 'product_id': 'category'}
df_interactions = pd.read_csv('interactions.csv', usecols=['user_id', 'product_id'], dtype=dtypes)

# Implicit Feedback: Assign a rating of 1.0 for every interaction to fix the missing column error
df_interactions['rating'] = 1.0

print("⚙️ Creating Sparse Interaction Matrix...")
# Map strings to integers for the matrix
user_codes = df_interactions['user_id'].cat.codes
item_codes = df_interactions['product_id'].cat.codes

# A CSR Matrix only stores non-zero values, preventing memory crashes
interaction_matrix = csr_matrix((df_interactions['rating'], (user_codes, item_codes)))

print("⚙️ Training TruncatedSVD...")
# n_components=50 extracts the most important features while keeping memory low
svd = TruncatedSVD(n_components=50, random_state=42)
item_factors = svd.fit_transform(interaction_matrix.T) # Transpose to get item-to-item features

print("💾 Saving Collaborative Model...")
with open('collab_model.pkl', 'wb') as f:
    pickle.dump({
        'item_factors': item_factors,
        'item_categories': df_interactions['product_id'].cat.categories
    }, f)

print("✅ Hybrid Models successfully trained and saved without exceeding RAM!")