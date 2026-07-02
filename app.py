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

# ---------- PERSONALIZATION ----------

def get_user_from_request():
    auth_header = request.headers.get("Authorization")
    if not auth_header or not auth_header.startswith("Bearer "):
        return None
    token = auth_header.split(" ")[1]
    try:
        user_response = supabase.auth.get_user(token)
        if user_response and user_response.user:
            return user_response.user.id
    except Exception as e:
        print(f"Auth error: {e}")
    return None

@app.route("/wishlist", methods=["GET"])
def get_wishlist():
    user_id = get_user_from_request()
    if not user_id:
        return jsonify({"error": "Unauthorized"}), 401
    try:
        response = supabase.table("wishlist").select("product_id, products(*)").eq("user_id", user_id).order("created_at", desc=True).execute()
        products = [item["products"] for item in response.data if item.get("products")]
        return jsonify(products)
    except Exception as e:
        print(f"Wishlist GET error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route("/wishlist", methods=["POST"])
def add_wishlist():
    user_id = get_user_from_request()
    if not user_id:
        return jsonify({"error": "Unauthorized"}), 401
    
    product_id = request.json.get("product_id")
    if not product_id:
        return jsonify({"error": "product_id required"}), 400
        
    try:
        supabase.table("wishlist").upsert({
            "user_id": user_id,
            "product_id": product_id
        }, on_conflict="user_id,product_id").execute()
        return jsonify({"success": True})
    except Exception as e:
        print(f"Wishlist POST error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route("/wishlist", methods=["DELETE"])
def remove_wishlist():
    user_id = get_user_from_request()
    if not user_id:
        return jsonify({"error": "Unauthorized"}), 401
    
    product_id = request.args.get("product_id") or (request.json.get("product_id") if request.is_json else None)
    if not product_id:
        return jsonify({"error": "product_id required"}), 400
        
    try:
        supabase.table("wishlist").delete().match({
            "user_id": user_id,
            "product_id": product_id
        }).execute()
        return jsonify({"success": True})
    except Exception as e:
        print(f"Wishlist DELETE error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route("/history/viewed", methods=["GET"])
def get_recently_viewed():
    user_id = get_user_from_request()
    if not user_id:
        return jsonify({"error": "Unauthorized"}), 401
    try:
        response = supabase.table("recently_viewed").select("product_id, viewed_at, products(*)").eq("user_id", user_id).order("viewed_at", desc=True).limit(30).execute()
        products = [item["products"] for item in response.data if item.get("products")]
        return jsonify(products)
    except Exception as e:
        print(f"Recently Viewed GET error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route("/history/viewed", methods=["POST"])
def add_recently_viewed():
    user_id = get_user_from_request()
    if not user_id:
        return jsonify({"error": "Unauthorized"}), 401
        
    product_id = request.json.get("product_id")
    if not product_id:
        return jsonify({"error": "product_id required"}), 400
        
    try:
        import datetime
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        supabase.table("recently_viewed").upsert({
            "user_id": user_id,
            "product_id": product_id,
            "viewed_at": now
        }, on_conflict="user_id,product_id").execute()
        
        count_res = supabase.table("recently_viewed").select("id, viewed_at").eq("user_id", user_id).order("viewed_at", desc=True).limit(100).execute()
        if len(count_res.data) > 30:
            threshold = count_res.data[29]['viewed_at']
            supabase.table("recently_viewed").delete().eq("user_id", user_id).lt("viewed_at", threshold).execute()
            
        return jsonify({"success": True})
    except Exception as e:
        print(f"Recently Viewed POST error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route("/history/search", methods=["GET"])
def get_search_history():
    user_id = get_user_from_request()
    if not user_id:
        return jsonify({"error": "Unauthorized"}), 401
    try:
        response = supabase.table("search_history").select("*").eq("user_id", user_id).order("searched_at", desc=True).limit(20).execute()
        return jsonify(response.data)
    except Exception as e:
        print(f"Search History GET error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route("/history/search", methods=["POST"])
def add_search_history():
    user_id = get_user_from_request()
    if not user_id:
        return jsonify({"error": "Unauthorized"}), 401
        
    query = request.json.get("query")
    results_count = request.json.get("results_count", 0)
    if not query:
        return jsonify({"error": "query required"}), 400
        
    try:
        import datetime
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        supabase.table("search_history").upsert({
            "user_id": user_id,
            "search_query": query,
            "results_count": results_count,
            "searched_at": now
        }, on_conflict="user_id,search_query").execute()
        
        count_res = supabase.table("search_history").select("id, searched_at").eq("user_id", user_id).order("searched_at", desc=True).limit(50).execute()
        if len(count_res.data) > 20:
            threshold = count_res.data[19]['searched_at']
            supabase.table("search_history").delete().eq("user_id", user_id).lt("searched_at", threshold).execute()

        return jsonify({"success": True})
    except Exception as e:
        print(f"Search History POST error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route("/history/search", methods=["DELETE"])
def clear_search_history():
    user_id = get_user_from_request()
    if not user_id:
        return jsonify({"error": "Unauthorized"}), 401
    try:
        supabase.table("search_history").delete().eq("user_id", user_id).execute()
        return jsonify({"success": True})
    except Exception as e:
        print(f"Search History DELETE error: {e}")
        return jsonify({"error": str(e)}), 500

# ---------- SEARCH & RECOMMEND ----------

def apply_filters_and_sort(q, filters, sort_by):
    if filters:
        if filters.get("category"):
            q = q.ilike("category", f"%{filters['category']}%")
        if filters.get("min_price"):
            try:
                q = q.gte("discounted_price", float(filters["min_price"]))
            except: pass
        if filters.get("max_price"):
            try:
                q = q.lte("discounted_price", float(filters["max_price"]))
            except: pass
        if filters.get("min_rating"):
            try:
                q = q.gte("rating", float(filters["min_rating"]))
            except: pass

    if sort_by == "newest":
        q = q.order("created_at", desc=True)
    elif sort_by == "highest_rated":
        q = q.order("rating", desc=True)
    elif sort_by == "lowest_price":
        q = q.order("discounted_price", desc=False)
    elif sort_by == "highest_price":
        q = q.order("discounted_price", desc=True)
    elif sort_by == "most_popular":
        q = q.order("rating_count", desc=True)
    else:
        q = q.order("rating_count", desc=True)
    
    return q

@app.route("/search", methods=["POST"])
def search_and_reco():
    data = request.json or {}
    query = re.sub(r'\s+', ' ', data.get("query", "").strip())
    filters = data.get("filters", {})
    sort_by = data.get("sort_by", "relevance")
    page = int(data.get("page", 1))
    limit = int(data.get("limit", 20))
    offset = (page - 1) * limit

    if not query and not filters:
        return jsonify({"results": [], "recommendations": [], "is_fallback": False, "fallback_query": "", "total_count": 0})

    results = []
    total_count = 0
    is_fallback = False

    def execute_query(base_q):
        q = apply_filters_and_sort(base_q, filters, sort_by)
        res = q.range(offset, offset + limit - 1).execute()
        return res.data, res.count

    if query:
        # 1. Substring Match
        try:
            base = supabase.table("products").select("*", count="exact").ilike("product_name", f"%{query}%")
            data, count = execute_query(base)
            if data:
                results, total_count = data, count
        except Exception as e:
            print(f"Substring search error: {e}")

        # 2. FTS
        if not results:
            try:
                words = [w for w in re.split(r'\W+', query) if w and len(w) > 1]
                if words:
                    fts_and = ' & '.join(words)
                    base = supabase.table("products").select("*", count="exact").text_search("fts", fts_and)
                    data, count = execute_query(base)
                    if data:
                        results, total_count = data, count
                    else:
                        fts_or = ' | '.join(words)
                        base = supabase.table("products").select("*", count="exact").text_search("fts", fts_or)
                        data, count = execute_query(base)
                        if data:
                            results, total_count = data, count
            except Exception as e:
                print(f"FTS search error: {e}")

        # 3. Category Match
        if not results:
            try:
                base = supabase.table("products").select("*", count="exact").ilike("category", f"%{query}%")
                data, count = execute_query(base)
                if data:
                    results, total_count = data, count
                    is_fallback = True
            except Exception as e:
                print(f"Category search error: {e}")
    else:
        # Browsing via filters
        try:
            base = supabase.table("products").select("*", count="exact")
            data, count = execute_query(base)
            if data:
                results, total_count = data, count
        except Exception as e:
            print(f"Filter browse error: {e}")

    # 4. Fallback Popular if completely empty and no filters
    if not results and not filters:
        try:
            base = supabase.table("products").select("*", count="exact")
            data, count = execute_query(base)
            if data:
                results, total_count = data, count
                is_fallback = True
        except Exception as e:
            pass

    if not results:
        return jsonify({"results": [], "recommendations": [], "is_fallback": False, "fallback_query": query, "total_count": 0})

    # Recommendations logic
    target_id = results[0].get('product_id')
    recommendations = []

    if target_id and corr_matrix is not None and target_id in product_ids:
        try:
            idx = product_ids.index(target_id)
            similar_indices = corr_matrix[idx].argsort()[-9:-1][::-1] # 8 products
            reco_ids = [product_ids[i] for i in similar_indices]

            reco_response = supabase.table("products").select("*").in_("product_id", reco_ids).execute()
            recommendations = reco_response.data
        except Exception as e:
            print(f"SVD Recommendation error: {e}")

    if len(recommendations) < 8:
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
                    .limit(8)
                    .execute()
                )
                recommendations = reco_response.data
            except Exception as e:
                pass

    return jsonify({
        "results": results,
        "recommendations": recommendations,
        "is_fallback": is_fallback,
        "fallback_query": query if is_fallback else "",
        "total_count": total_count
    })

@app.route("/similar", methods=["POST"])
def get_similar_products():
    data = request.json or {}
    product_id = data.get("product_id")
    category = data.get("category", "")
    price = data.get("price")
    title = data.get("title", "")
    
    if not product_id:
        return jsonify([])
        
    try:
        query = supabase.table("products").select("*").neq("product_id", product_id)
        
        base_cat = category.split('|')[0] if '|' in category else category
        if base_cat:
            query = query.ilike("category", f"%{base_cat}%")
            
        if price:
            try:
                p = float(price)
                query = query.gte("discounted_price", p * 0.5).lte("discounted_price", p * 1.5)
            except: pass
            
        response = query.order("rating_count", desc=True).limit(8).execute()
        return jsonify(response.data)
    except Exception as e:
        print(f"Similar products error: {e}")
        return jsonify([])

if __name__ == "__main__":
    app.run(debug=True, port=5000)