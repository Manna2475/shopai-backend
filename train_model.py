import pandas as pd
import numpy as np
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from sklearn.decomposition import TruncatedSVD # <--- For Collaborative Filtering

# ==========================================
# CONFIGURATION
# ==========================================
PRODUCT_FILE = 'ready_for_training.csv'
INTERACTION_FILE = 'interactions.csv'

# ==========================================
# 1. TRAIN CONTENT-BASED MODEL (TF-IDF)
# ==========================================
print("⏳ Loading Product Data...")
try:
    df = pd.read_csv(PRODUCT_FILE)
    df['combined_features'] = df['product_name'] + " " + df['category'] + " " + df['about_product']
    df['combined_features'] = df['combined_features'].fillna('')
except FileNotFoundError:
    print("❌ Error: Run 'convert_data.py' first!")
    exit()

print("🧠 Training Content Model (TF-IDF)...")
# Limit to 5000 features for speed
tfidf = TfidfVectorizer(stop_words='english', max_features=5000)
tfidf_matrix = tfidf.fit_transform(df['combined_features'])
cosine_sim = linear_kernel(tfidf_matrix, tfidf_matrix)

# Save Content Model
print("💾 Saving Content Model...")
with open("svd_model.pkl", "wb") as f: # Kept name 'svd_model' to match your old code, but it's Cosine Sim
    pickle.dump(cosine_sim, f)

# Save Product Lookup Data
product_data = df[['product_id', 'product_name', 'category', 'discounted_price', 'actual_price', 'rating', 'rating_count', 'img_link', 'product_link']]
product_data.to_pickle("product_data.pkl")
with open("product_ids.pkl", "wb") as f:
    pickle.dump(list(df['product_id']), f)

# ==========================================
# 2. TRAIN COLLABORATIVE MODEL (SVD)
# ==========================================
print("🤝 Training Collaborative Model (SVD)...")

try:
    interactions = pd.read_csv(INTERACTION_FILE)
    
    # Create Matrix: Rows = Users, Cols = Products
    # We use a Pivot Table. Fill NaN with 0 (no interaction).
    user_item_matrix = interactions.pivot_table(
        index='user_id', 
        columns='product_id', 
        values='interaction_score'
    ).fillna(0)
    
    # Dimensionality Reduction (SVD)
    # Compresses the user behavior into 20 "latent features"
    svd = TruncatedSVD(n_components=20, random_state=42)
    latent_matrix = svd.fit_transform(user_item_matrix)
    
    # Calculate User-User Similarity Matrix
    user_similarity = np.corrcoef(latent_matrix)
    
    # Save Collaborative Model
    with open("collab_model.pkl", "wb") as f:
        pickle.dump(user_similarity, f)
        
    # Save User Index (to find row number for a User ID)
    with open("user_index.pkl", "wb") as f:
        pickle.dump(user_item_matrix.index.tolist(), f)
    
    # Save Product Index (to map columns back to product IDs)
    with open("collab_product_index.pkl", "wb") as f:
        pickle.dump(user_item_matrix.columns.tolist(), f)
        
    print(f"✅ Hybrid Models Trained Successfully!")

except Exception as e:
    print(f"⚠️ Collaborative Training Failed (Data might be too sparse): {e}")
    # Create empty files to prevent app crash
    with open("collab_model.pkl", "wb") as f: pickle.dump([], f)
    with open("user_index.pkl", "wb") as f: pickle.dump([], f)