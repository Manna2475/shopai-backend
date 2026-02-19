from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import numpy as np

# This is the "app" that Gunicorn is looking for!
app = Flask(__name__)
CORS(app) # Allows your frontend to talk to this backend

print("⏳ Loading Models...")
# --- Load the Models ---
try:
    with open('content_model.pkl', 'rb') as f:
        content_data = pickle.load(f)
        nn_model = content_data['model']
        content_df = content_data['data']

    with open('collab_model.pkl', 'rb') as f:
        collab_data = pickle.load(f)
        item_factors = collab_data['item_factors']
        item_product_ids = list(collab_data['item_categories'])
    print("✅ Models loaded successfully!")
except FileNotFoundError:
    print("⚠️ Models not found. They will be generated during the Render build.")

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
        
        # Fetch the actual names AND image links/prices for the final output
        desired_columns = ['product_id', 'product_name', 'img_link', 'product_link', 'discounted_price', 'rating', 'rating_count']
        available_columns = [col for col in desired_columns if col in content_df.columns]
        
        final_results = content_df[content_df['product_id'].isin(combined_product_ids)][available_columns].to_dict('records')
        return final_results

    except Exception as e:
        return {"error": str(e)}

# ==========================================
# API ENDPOINTS
# ==========================================

# --- The Search Endpoint ---
@app.route('/search', methods=['GET'])
def search_api():
    # Gets the search term from the frontend URL (e.g., ?q=cable)
    query = request.args.get('q', '').lower()
    
    if not query:
        return jsonify({"error": "No search query provided"}), 400
        
    try:
        # Find products where the name contains the search query
        matches = content_df[content_df['product_name'].str.lower().str.contains(query, na=False)]
        
        # Make sure we send the images, links, and prices to the frontend!
        desired_columns = ['product_id', 'product_name', 'img_link', 'product_link', 'discounted_price', 'rating', 'rating_count']
        available_columns = [col for col in desired_columns if col in content_df.columns]
        
        # Return the top 10 matches
        results = matches[available_columns].head(10).to_dict('records')
        return jsonify(results)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# --- The Recommend Endpoint ---
@app.route('/api/recommend', methods=['GET'])
def recommend_api():
    # Get the product_id from the URL (e.g., /api/recommend?product_id=B0012345)
    product_id = request.args.get('product_id')
    
    if not product_id:
        return jsonify({"error": "Please provide a product_id parameter"}), 400
        
    results = get_recommendations(product_id)
    return jsonify(results)

# --- Start the Server ---
if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)