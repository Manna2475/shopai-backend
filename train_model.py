import pandas as pd
import numpy as np
import pickle
from sklearn.decomposition import TruncatedSVD

# Load dataset
df = pd.read_csv('amazon.csv')

# ==========================================
# 1. CLEAN IMAGE URLS (The Fix)
# ==========================================
def clean_image_url(url):
    """
    Converts complex Amazon URLs like:
    https://m.media-amazon.com/images/W/WEBP_.../images/I/21rBnbHkW9L._SX300_.jpg
    To simple, permanent URLs:
    https://m.media-amazon.com/images/I/21rBnbHkW9L.jpg
    """
    if pd.isna(url):
        return ""
    
    # Check if it's an Amazon image
    if "images/I/" in url:
        # Extract the ID part after 'images/I/'
        try:
            # Split by 'images/I/' and take the second part
            part = url.split("images/I/")[1]
            # The ID is everything up to the first dot (e.g., "21rBnbHkW9L")
            image_id = part.split(".")[0]
            return f"https://m.media-amazon.com/images/I/{image_id}.jpg"
        except IndexError:
            return url # Return original if splitting fails
    return url

# Apply the cleaning function
print("🧹 Cleaning Image URLs...")
df['img_link'] = df['img_link'].apply(clean_image_url)

# ==========================================
# 2. REST OF YOUR PROCESSING
# ==========================================

# Clean pricing and rating data
df['discounted_price'] = df['discounted_price'].astype(str).str.replace('₹', '').str.replace(',', '').astype(float)
df['actual_price'] = df['actual_price'].astype(str).str.replace('₹', '').str.replace(',', '').astype(float)
df['rating'] = pd.to_numeric(df['rating'], errors='coerce').fillna(3.5)

# Prepare Product Data for Frontend
product_data = df[['product_id', 'product_name', 'category', 'discounted_price', 
                   'img_link', 'product_link', 'rating', 'rating_count']].drop_duplicates('product_id')

# Collaborative Filtering (SVD)
# (Using rating as the value)
user_product_matrix = df.pivot_table(index='user_id', columns='product_id', values='rating').fillna(0)

# Apply SVD
svd = TruncatedSVD(n_components=10)
matrix_svd = svd.fit_transform(user_product_matrix.T)
corr_matrix = np.corrcoef(matrix_svd)

# Save Files
with open("svd_model.pkl", "wb") as f:
    pickle.dump(corr_matrix, f)

product_data.to_pickle("product_data.pkl")
product_ids = list(user_product_matrix.columns)

with open("product_ids.pkl", "wb") as f:
    pickle.dump(product_ids, f)

print("✅ Training Complete. URL Cleaning Applied.")