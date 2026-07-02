import os
import re
from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
from supabase import create_client, Client
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

app = Flask(__name__)
CORS(app)

# Initialize Supabase
SUPABASE_URL = os.environ.get("SUPABASE_URL", "https://placeholder.supabase.co")
SUPABASE_KEY = os.environ.get("SUPABASE_KEY", "placeholder-key")
supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

# Load Data for ML recommendations
try:
    with open("svd_model.pkl", "rb") as f:
        corr_matrix = pickle.load(f)
    with open("product_ids.pkl", "rb") as f:
        product_ids = pickle.load(f)
except FileNotFoundError:
    print("Warning: ML model files not found. SVD recommendations will be disabled.")
    corr_matrix = None
    product_ids = []

# ---------- GET ALL PRODUCTS ----------
@app.route("/products", methods=["GET"])
def get_products():
    try:
        response = supabase.table("products").select("*").limit(50).execute()
        return jsonify(response.data)
    except Exception as e:
        print(f"Error fetching products: {e}")
        return jsonify([])

# ---------- SEARCH & RECOMMEND ----------
@app.route("/search", methods=["POST"])
def search_and_reco():
    # Trim and normalize whitespace
    query = re.sub(r'\s+', ' ', request.json.get("query", "").strip())

    if not query:
        return jsonify({"results": [], "recommendations": [], "is_fallback": False, "fallback_query": ""})

    results = []
    is_fallback = False

    # 1. Substring Match (case-insensitive via ilike) ordered by rating_count for relevance
    try:
        response = (
            supabase.table("products")
            .select("*")
            .ilike("product_name", f"%{query}%")
            .order("rating_count", desc=True)
            .limit(10)
            .execute()
        )
        if response.data:
            results = response.data
    except Exception as e:
        print(f"Substring search error: {e}")

    # 2. Full-Text Search (to_tsvector via Supabase textSearch)
    if not results:
        try:
            # Build FTS query: keep only alphanumeric words and join with & (AND logic)
            words = [w for w in re.split(r'\W+', query) if w and len(w) > 1]
            if words:
                # Try exact phrase first, then fallback to OR logic for partial
                fts_and = ' & '.join(words)
                response = supabase.table("products").select("*").text_search("fts", fts_and).limit(10).execute()
                if response.data:
                    results = response.data
                else:
                    # Try OR logic (any word) if AND yields nothing
                    fts_or = ' | '.join(words)
                    response = supabase.table("products").select("*").text_search("fts", fts_or).limit(10).execute()
                    if response.data:
                        results = response.data
        except Exception as e:
            print(f"FTS search error: {e}")

    # 3. Category Match (case-insensitive) ordered by rating_count
    if not results:
        try:
            response = (
                supabase.table("products")
                .select("*")
                .ilike("category", f"%{query}%")
                .order("rating_count", desc=True)
                .limit(10)
                .execute()
            )
            if response.data:
                results = response.data
                is_fallback = True
        except Exception as e:
            print(f"Category search error: {e}")

    # 4. Popular Products
    if not results:
        try:
            response = (
                supabase.table("products")
                .select("*")
                .order("rating_count", desc=True)
                .limit(10)
                .execute()
            )
            if response.data:
                results = response.data
                is_fallback = True
        except Exception as e:
            print(f"Popular products fetch error: {e}")

    # 5. Recently Added Products
    if not results:
        try:
            response = (
                supabase.table("products")
                .select("*")
                .order("created_at", desc=True)
                .limit(10)
                .execute()
            )
            if response.data:
                results = response.data
                is_fallback = True
        except Exception as e:
            print(f"Recent products fetch error: {e}")

    # If everything fails (table is empty), return empty
    if not results:
        return jsonify({"results": [], "recommendations": [], "is_fallback": False, "fallback_query": query})

    # Get details of the first matched product to drive recommendations
    target_id = results[0].get('product_id')
    recommendations = []

    # Recommendations using SVD if product exists in the original dataset
    if target_id and corr_matrix is not None and target_id in product_ids:
        try:
            idx = product_ids.index(target_id)
            similar_indices = corr_matrix[idx].argsort()[-6:-1][::-1]
            reco_ids = [product_ids[i] for i in similar_indices]

            # Fetch recommended products from PostgreSQL
            reco_response = supabase.table("products").select("*").in_("product_id", reco_ids).execute()
            recommendations = reco_response.data
        except Exception as e:
            print(f"SVD Recommendation error: {e}")

    # Fallback recommendations: Products from the same category
    if not recommendations:
        cat = results[0].get('category', '')
        if cat:
            try:
                base_cat = cat.split('|')[0] if '|' in cat else cat
                reco_response = (
                    supabase.table("products")
                    .select("*")
                    .ilike("category", f"%{base_cat}%")
                    .neq("product_id", target_id)
                    .order("rating_count", desc=True)
                    .limit(5)
                    .execute()
                )
                recommendations = reco_response.data
            except Exception as e:
                print(f"Fallback recommendation error: {e}")

    return jsonify({
        "results": results,
        "recommendations": recommendations,
        "is_fallback": is_fallback,
        "fallback_query": query if is_fallback else ""
    })

if __name__ == "__main__":
    app.run(debug=True, port=5000)