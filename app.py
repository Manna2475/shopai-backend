from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import numpy as np
import pandas as pd

# This is the "app" that Gunicorn is looking for!
app = Flask(__name__)
CORS(app) # Allows your frontend to talk to this backend

print("⏳ Loading Models and Data...")
try:
    # Load ML models
    with open('content_model.pkl', 'rb') as f:
        content_data = pickle.load(f)
        nn_model = content_data['model']
        content_df = content_data['data']

    with open('collab_model.pkl', 'rb') as f:
        collab_data = pickle.load(f)
        item_factors = collab_data['item_factors']
        item_product_ids = list(collab_data['item_categories'])
        
    # Load full dataset
    full_df = pd.read_csv('amazon.csv')
    
    # ==========================================
    # --- DATA CLEANING ---
    # ==========================================
    
    # 1. Fix Images: Split by '|' and keep only the first image link
    full_df['img_link'] = full_df['img_link'].astype(str).apply(lambda x: x.split('|')[0] if pd.notnull(x) else "")
    
    # 2. Filter: Only keep products that have a valid image URL starting with 'http'
    full_df = full_df[full_df['img_link'].str.startswith('http')]
    
    # 3. Fix Prices: Remove '₹' and ',' so the React frontend doesn't show "NaN"
    if 'discounted_price' in full_df.columns:
        full_df['discounted_price'] = full_df['discounted_price'].astype(str).str.replace('₹', '', regex=False).str.replace(',', '', regex=False)
        full_df['discounted_price'] = pd.to_numeric(full_df['discounted_price'], errors='coerce').fillna(0)

    print("✅ Models and Data loaded successfully!")
except FileNotFoundError as e:
    print(f"⚠️ Missing file: {e}")

# --- The Hybrid Recommendation Function ---
def get_recommendations(target_product_id, top_n=5):
    try:
        if target_product_id not in content_df['product_id'].values:
            return {"error": "Product not found in database"}

        # 1. Get the index of the requested product
        item_idx_content = content_df[content_df['product_id'] == target_product_id].index[0]
        
        # 2. Content-Based: Find Nearest Neighbors
        distances, indices = nn_model.kneighbors(
            nn_model._fit_X[item_idx_content].reshape(1, -1), 
            n_neighbors=top_n + 1
        )
        content_recs = content_df.iloc[indices[0][1:]]['product_id'].tolist()

        # 3. Collaborative: Find similar items using SVD dot product
        collab_recs = []
        if target_product_id in item_product_ids:
            item_idx_collab = item_product_ids.index(target_product_id)
            target_vector = item_factors[item_idx_collab]
            
            scores = np.dot(item_factors, target_vector)
            top_collab_indices = np.argsort(scores)[::-1][1:top_n+1]
            collab_recs = [item_product_ids[i] for i in top_collab_indices]

        # 4. Hybrid Output: Combine and remove duplicates
        combined_product_ids = list(dict.fromkeys(content_recs + collab_recs))[:top_n]
        
        desired_columns = ['product_id', 'product_name', 'img_link', 'product_link', 'discounted_price', 'rating', 'rating_count']
        final_results = full_df[full_df['product_id'].isin(combined_product_ids)][desired_columns].fillna("").to_dict('records')
        return final_results

    except Exception as e:
        return {"error": str(e)}

# ==========================================
# API ENDPOINTS
# ==========================================

@app.route('/search', methods=['GET'])
def search_api():
    query = request.args.get('q', '').lower()
    
    if not query:
        return jsonify({"error": "No search query provided"}), 400
        
    try:
        matches = full_df[full_df['product_name'].str.lower().str.contains(query, na=False)]
        desired_columns = ['product_id', 'product_name', 'img_link', 'product_link', 'discounted_price', 'rating', 'rating_count']
        results = matches[desired_columns].head(10).fillna("").to_dict('records')
        return jsonify(results)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/recommend', methods=['GET'])
def recommend_api():
    product_id = request.args.get('product_id')
    
    if not product_id:
        return jsonify({"error": "Please provide a product_id parameter"}), 400
        
    results = get_recommendations(product_id)
    return jsonify(results)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)