from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import pickle
import numpy as np

app = Flask(__name__)
CORS(app)

# Load Data
with open("svd_model.pkl", "rb") as f:
    corr_matrix = pickle.load(f)
with open("product_ids.pkl", "rb") as f:
    product_ids = pickle.load(f)
product_data = pd.read_pickle("product_data.pkl")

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
        similar_indices = corr_matrix[idx].argsort()[-6:-1][::-1]
        reco_ids = [product_ids[i] for i in similar_indices]
        recommendations = product_data[product_data['product_id'].isin(reco_ids)]
    except ValueError:
        recommendations = pd.DataFrame()

    return jsonify({
        "results": matched.head(10).to_dict(orient="records"),
        "recommendations": recommendations.to_dict(orient="records")
    })

if __name__ == "__main__":
    app.run(debug=True, port=5000)