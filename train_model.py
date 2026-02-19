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
tfidf = TfidfVectorizer(stop_words='english', max_features=5000, dtype=np.float32)
tfidf_matrix = tfidf.fit_transform(df_content['tags'])

print("⚙️ Training Nearest Neighbors...")
content_model = NearestNeighbors(metric='cosine', algorithm='brute')
content_model.fit(tfidf_matrix)

print("💾 Saving Content Model...")
with open('content_model.pkl', 'wb') as f:
    pickle.dump({
        'model': content_model,
        'vectorizer': tfidf,
        'data': df_content[['product_id', 'product_name']]
    }, f)

# CRITICAL: Delete variables to free up RAM before the next step
del df_content, tfidf_matrix, content_model, tfidf
gc.collect()


# ==========================================
# 2. COLLABORATIVE MODEL (Memory Optimized)
# ==========================================
print("⏳ Loading interaction data for Collaborative filtering...")
# Using product_id instead of asin
dtypes = {'user_id': 'category', 'product_id': 'category', 'rating': 'float32'}
df_interactions = pd.read_csv('interactions.csv', usecols=['user_id', 'product_id', 'rating'], dtype=dtypes)

print("⚙️ Creating Sparse Interaction Matrix...")
user_codes = df_interactions['user_id'].cat.codes
item_codes = df_interactions['product_id'].cat.codes
interaction_matrix = csr_matrix((df_interactions['rating'], (user_codes, item_codes)))

print("⚙️ Training TruncatedSVD...")
svd = TruncatedSVD(n_components=50, random_state=42)
item_factors = svd.fit_transform(interaction_matrix.T)

print("💾 Saving Collaborative Model...")
with open('collab_model.pkl', 'wb') as f:
    pickle.dump({
        'item_factors': item_factors,
        'item_categories': df_interactions['product_id'].cat.categories
    }, f)

print("✅ Hybrid Models successfully trained and saved without exceeding RAM!")