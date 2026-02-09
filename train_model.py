import pandas as pd
import numpy as np
import pickle
from sklearn.decomposition import TruncatedSVD

# Load dataset
df = pd.read_csv('amazon.csv')

# Clean pricing and rating data
df['discounted_price'] = df['discounted_price'].str.replace('₹', '').str.replace(',', '').astype(float)
df['actual_price'] = df['actual_price'].str.replace('₹', '').str.replace(',', '').astype(float)
df['rating'] = pd.to_numeric(df['rating'], errors='coerce').fillna(3.5)

# 1. Prepare Product Data for Frontend
product_data = df[['product_id', 'product_name', 'category', 'discounted_price', 
                   'img_link', 'product_link', 'rating']].drop_duplicates('product_id')

# 2. Collaborative Filtering (User-Item Matrix)
# Creating a dummy user-item matrix since the dataset has user_id strings
# We'll use product names and categories for content-based search as well
user_product_matrix = df.pivot_table(index='user_id', columns='product_id', values='rating').fillna(0)

# Apply SVD
svd = TruncatedSVD(n_components=10)
matrix_svd = svd.fit_transform(user_product_matrix.T) # We transpose to get product similarities
corr_matrix = np.corrcoef(matrix_svd)

# Save Files
with open("svd_model.pkl", "wb") as f:
    pickle.dump(corr_matrix, f)

# Save product list and indices for mapping
product_data.to_pickle("product_data.pkl")
product_ids = list(user_product_matrix.columns)
with open("product_ids.pkl", "wb") as f:
    pickle.dump(product_ids, f)

print("✅ Training Complete. Files saved: svd_model.pkl, product_data.pkl, product_ids.pkl")