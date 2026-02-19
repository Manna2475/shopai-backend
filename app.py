from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import pickle
import numpy as np

app = Flask(__name__)
CORS(app)

print("⏳ Loading Models and Data...")
# Load Data
with open("svd_model.pkl", "rb") as f:
    corr_matrix = pickle.load(f)
with open("product_ids.pkl", "rb") as f:
    product_ids = pickle.load(f)
product_data = pd.read_pickle("product_data.pkl")

# ==========================================
# --- CRUCIAL DATA CLEANING ---
# ==========================================
# 1. Split image URLs by '|' and keep only the first one
product_data['img_link'] = product_data['img_link'].astype(str).apply(lambda x: x.split('|')[0] if pd.notnull(x) else "")

# 2. Clean the prices (remove ₹ and commas) so React doesn't show NaN
if 'discounted_price' in product_data.columns:
    product_data['discounted_price'] = product_data['discounted_price'].astype(str).str.replace('₹', '', regex=False).str.replace(',', '', regex=False)
    product_data['discounted_price'] = pd.to_numeric(product_data['discounted_price'], errors='coerce').fillna(0)
print("✅ Models and Data loaded successfully!")

# ---------- GET ALL PRODUCTS ----------
@app.route("/products", methods=["GET"])
def get_products():
    return jsonify(product_data.head(50).to_dict(orient="records"))

# ---------- SEARCH & RECOMMEND ----------
@app.route("/search", methods=["POST"])
def search_and_reco():
    query = request.json.get("query", "").lower()
    
    # Filter products based on query
    matched = product_data[product_data['product_name'].str.lower().str.contains(query)]
    
    if matched.empty:
        return jsonify({"results": [], "recommendations": []})

    # Get details of the first matched product
    target_id = matched.iloc[0]['product_id']
    
    # Recommendations based on similarity matrix
    try:
        idx = product_ids.index(target_id)
        # Get the top 5 similar indices
        similar_indices = corr_matrix[idx].argsort()[-6:-1][::-1]
        reco_ids = [product_ids[i] for i in similar_indices]
        recommendations = product_data[product_data['product_id'].isin(reco_ids)]
    except ValueError:
        recommendations = pd.DataFrame()

    return jsonify({
        # Let's send 30 results instead of 10, just in case some images are dead and get hidden!
        "results": matched.head(30).to_dict(orient="records"),
        "recommendations": recommendations.to_dict(orient="records")
    })

if __name__ == "__main__":
    app.run(debug=True, port=5000)