from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)
CORS(app) # Allows your frontend to talk to this backend

print("⏳ Loading Models and Data...")
try:
    # 1. Load the models your train_model.py ACTUALLY generated!
    with open('content_model.pkl', 'rb') as f:
        content_data = pickle.load(f)
        nn_model = content_data['model']
        content_df = content_data['data']

    with open('collab_model.pkl', 'rb') as f:
        collab_data = pickle.load(f)
        item_factors = collab_data['item_factors']
        item_product_ids = list(collab_data['item_categories'])
        
    # 2. Load the full dataset downloaded by your curl command
    full_df = pd.read_csv('amazon.csv')
    
    # ==========================================
    # --- CRUCIAL DATA CLEANING ---
    # ==========================================
    # Fix Images: Split by '|' and take the first image
    full_df['img_link'] = full_df['img_link'].astype(str).apply(lambda x: x.split('|')[0] if pd.notnull(x) else "")
    
    # NEW FIX: Strip Amazon's dead WEBP wrapper from the URL using regex
    full_df['img_link'] = full_df['img_link'].str.replace(r'/images/W/WEBP_[^/]+', '', regex=True)
    
    # Fix Prices so React doesn't show NaN
    if 'discounted_price' in full_df.columns:
        full_df['discounted_price'] = full_df['discounted_price'].astype(str).str.replace('₹', '', regex=False).str.replace(',', '', regex=False)
        full_df['discounted_price'] = pd.to_numeric(full_df['discounted_price'], errors='coerce').fillna(0)

    print("✅ Models and Data loaded successfully!")
except Exception as e:
    print(f"⚠️ Error loading files: {e}")

# --- The Recommendation Logic ---
def get_recommendations(target_product_id, top_n=6):
    try:
        if target_product_id not in content_df['product_id'].values:
            return []

        item_idx_content = content_df[content_df['product_id'] == target_product_id].index[0]
        
        distances, indices = nn_model.kneighbors(
            nn_model._fit_X[item_idx_content].reshape(1, -1), 
            n_neighbors=top_n + 1
        )
        content_recs = content_df.iloc[indices[0][1:]]['product_id'].tolist()

        collab_recs = []
        if target_product_id in item_product_ids:
            item_idx_collab = item_product_ids.index(target_product_id)
            target_vector = item_factors[item_idx_collab]
            
            scores = np.dot(item_factors, target_vector)
            top_collab_indices = np.argsort(scores)[::-1][1:top_n+1]
            collab_recs = [item_product_ids[i] for i in top_collab_indices]

        combined_product_ids = list(dict.fromkeys(content_recs + collab_recs))[:top_n]
        
        desired_columns = ['product_id', 'product_name', 'img_link', 'product_link', 'discounted_price', 'rating', 'rating_count']
        final_results = full_df[full_df['product_id'].isin(combined_product_ids)][desired_columns].fillna("").to_dict('records')
        return final_results

    except Exception as e:
        return []

# ==========================================
# API ENDPOINTS
# ==========================================

@app.route('/search', methods=['POST'])
def search_and_reco():
    # Gets the JSON query from your new App.jsx
    query = request.json.get("query", "").lower()
    
    if not query:
        return jsonify({"results": [], "recommendations": []})
        
    try:
        # Search the database
        matches = full_df[full_df['product_name'].str.lower().str.contains(query, na=False)]
        
        if matches.empty:
            return jsonify({"results": [], "recommendations": []})
            
        desired_columns = ['product_id', 'product_name', 'img_link', 'product_link', 'discounted_price', 'rating', 'rating_count']
        
        # 1. Get Search Results (grab 30 in case some have broken Amazon links)
        results = matches[desired_columns].head(30).fillna("").to_dict('records')
        
        # 2. Get Recommendations based on the FIRST search result
        target_id = matches.iloc[0]['product_id']
        recos = get_recommendations(target_id, top_n=6)
        
        # Send both back to React at the exact same time!
        return jsonify({
            "results": results,
            "recommendations": recos
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)