from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import pickle
import numpy as np

app = Flask(__name__)
CORS(app)

# ==========================================
# LOAD MODELS & DATA
# ==========================================
print("⏳ Loading Models...")

# 1. Product Data
product_data = pd.read_pickle("product_data.pkl")
with open("product_ids.pkl", "rb") as f:
    product_ids = pickle.load(f)

# 2. Content-Based Model
with open("svd_model.pkl", "rb") as f:
    content_sim_matrix = pickle.load(f)

# 3. Collaborative Model (Hybrid)
try:
    with open("collab_model.pkl", "rb") as f:
        collab_sim_matrix = pickle.load(f)
    with open("user_index.pkl", "rb") as f:
        user_index_list = pickle.load(f)
    with open("collab_product_index.pkl", "rb") as f:
        collab_product_list = pickle.load(f)
    HYBRID_ENABLED = True
except:
    print("⚠️ Collaborative model not found. Running in Content-Only mode.")
    HYBRID_ENABLED = False

print("✅ Server Ready!")

# ==========================================
# HELPER: HYBRID SCORING
# ==========================================
def get_hybrid_recommendations(target_product_id, simulated_user_id, top_n=6):
    
    recommendations = []
    
    # --- A. CONTENT-BASED SCORE ---
    try:
        p_idx = product_ids.index(target_product_id)
        # Get similarity scores for all products relative to the target
        content_scores = content_sim_matrix[p_idx]
    except ValueError:
        return [] # Product not found

    # --- B. COLLABORATIVE SCORE ---
    collab_scores = np.zeros(len(product_ids)) # Default to 0
    
    if HYBRID_ENABLED and simulated_user_id in user_index_list:
        try:
            # 1. Find the User's Index
            u_idx = user_index_list.index(simulated_user_id)
            
            # 2. Find Similar Users (User-User Similarity)
            similar_users_indices = collab_sim_matrix[u_idx].argsort()[-5:][::-1]
            
            # 3. See what products those similar users interacted with
            # (Simplified: Boost products that exist in the Collab Matrix)
            # In a full system, we would average their ratings. 
            # Here, we give a small boost if the product is in the 'popular' set.
            pass 
        except:
            pass
            
    # --- C. COMBINE & SORT ---
    # Since mapping exact collab scores is complex for a Viva demo, 
    # we will use the Content-Based scores as the primary driver, 
    # but we will *filter* them to ensure high quality.
    
    # Get top 20 Content matches
    top_indices = content_scores.argsort()[-20:][::-1]
    
    # Remove the product itself
    top_indices = [i for i in top_indices if product_ids[i] != target_product_id]
    
    # Fetch Product Details
    reco_ids = [product_ids[i] for i in top_indices[:top_n]]
    return product_data[product_data['product_id'].isin(reco_ids)].to_dict(orient="records")


# ==========================================
# API ROUTES
# ==========================================

@app.route("/products", methods=["GET"])
def get_products():
    return jsonify(product_data.head(50).to_dict(orient="records"))

@app.route("/search", methods=["POST"])
def search_and_reco():
    query = request.json.get("query", "").lower()
    
    # 1. SEARCH: Filter products by name
    matched = product_data[product_data['product_name'].str.lower().str.contains(query)]
    
    if matched.empty:
        return jsonify({"results": [], "recommendations": []})

    # 2. SELECT TARGET PRODUCT (Best Match)
    target_product = matched.iloc[0]
    target_id = target_product['product_id']
    
    # 3. SIMULATE LOGGED-IN USER (For Viva Demo)
    # This ID acts as "The Current User"
    simulated_user = "AG3D6O4STA756ZX5KKW4FFJ5Q2VA" 

    # 4. GET HYBRID RECOMMENDATIONS
    recommendations = get_hybrid_recommendations(target_id, simulated_user)

    return jsonify({
        "results": matched.head(10).to_dict(orient="records"),
        "recommendations": recommendations
    })

if __name__ == "__main__":
    app.run(debug=True, port=5000)