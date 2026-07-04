import os
import re
import time
from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
from supabase import create_client, Client
from dotenv import load_dotenv
import recommender as rec

# Load environment variables
load_dotenv()

app = Flask(__name__)

# CORS — explicitly allow the Authorization header so that OPTIONS preflight
# responses include Access-Control-Allow-Headers: Authorization.
# Without this, browsers silently block all /admin/* requests.
# Set FRONTEND_ORIGIN in your Render environment variables for production.
_frontend_origin = os.environ.get(
    "FRONTEND_ORIGIN",
    "http://localhost:5173"   # default for local dev
)
# Always include localhost variants for dev, plus the configured production origin.
_allowed_origins = list({
    "http://localhost:5173",
    "http://localhost:5174",
    _frontend_origin,
})

CORS(
    app,
    origins=_allowed_origins,
    supports_credentials=True,
    allow_headers=["Content-Type", "Authorization"],
    methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
)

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
    """Phase 7 – Intelligent Hybrid Search & Recommendation.
    Backward-compatible: same request/response contract as before.
    New optional response fields: confidence (per result), suggestions, trending.
    """
    t_start = time.time()
    body = request.json or {}
    raw_query = re.sub(r'\s+', ' ', body.get("query", "").strip())
    filters  = body.get("filters", {})
    sort_by  = body.get("sort_by", "relevance")
    page     = int(body.get("page", 1))
    limit    = int(body.get("limit", 20))
    offset   = (page - 1) * limit

    # ── 1. Query Normalization & Variant Expansion ─────────────
    norm_query = rec.normalize_query(raw_query) if raw_query else ""
    variants   = rec.expand_query_variants(raw_query) if raw_query else []

    if not norm_query and not filters:
        return jsonify({
            "results": [], "recommendations": [],
            "is_fallback": False, "fallback_query": "",
            "total_count": 0, "suggestions": [], "trending": []
        })

    # ── 2. Personalization Context (one batch, no N+1) ─────────
    user_id = get_user_from_request()
    personalization_ids = None
    top_searches = []

    if user_id:
        try:
            wl_rows  = supabase.table("wishlist").select("product_id").eq("user_id", user_id).execute().data
            rv_rows  = supabase.table("recently_viewed").select("product_id").eq("user_id", user_id).order("viewed_at", desc=True).limit(30).execute().data
            sh_rows  = supabase.table("search_history").select("search_query").eq("user_id", user_id).order("searched_at", desc=True).limit(20).execute().data
            personalization_ids = rec.build_personalization_ids(wl_rows, rv_rows, sh_rows)
            top_searches = [r["search_query"] for r in sh_rows if r.get("search_query")]
        except Exception as e:
            print(f"Personalization fetch error: {e}")

    # ── 3. Multi-Variant Search (tries normalized → raw → tokens) 
    results     = []
    total_count = 0
    is_fallback = False
    matched_variant = norm_query

    def execute_query(base_q):
        q = apply_filters_and_sort(base_q, filters, sort_by)
        res = q.range(offset, offset + limit - 1).execute()
        return res.data or [], (res.count or 0)

    if norm_query:
        for variant in variants:
            if results:
                break
            # 3a. Substring match on product name
            try:
                base = supabase.table("products").select("*", count="exact").ilike("product_name", f"%{variant}%")
                data, count = execute_query(base)
                if data:
                    results, total_count, matched_variant = data, count, variant
                    break
            except Exception as e:
                print(f"Substring error [{variant}]: {e}")

            # 3b. Full-Text Search (AND then OR)
            try:
                words = [w for w in re.split(r'\W+', variant) if w and len(w) > 1]
                if words:
                    fts_and = ' & '.join(words)
                    base = supabase.table("products").select("*", count="exact").text_search("fts", fts_and)
                    data, count = execute_query(base)
                    if data:
                        results, total_count, matched_variant = data, count, variant
                        break
                    fts_or = ' | '.join(words)
                    base = supabase.table("products").select("*", count="exact").text_search("fts", fts_or)
                    data, count = execute_query(base)
                    if data:
                        results, total_count, matched_variant = data, count, variant
                        break
            except Exception as e:
                print(f"FTS error [{variant}]: {e}")

        # 3c. Category match (fallback within the query loop)
        if not results:
            try:
                base = supabase.table("products").select("*", count="exact").ilike("category", f"%{norm_query}%")
                data, count = execute_query(base)
                if data:
                    results, total_count = data, count
                    is_fallback = True
            except Exception as e:
                print(f"Category search error: {e}")
    else:
        # Filter-only browse
        try:
            base = supabase.table("products").select("*", count="exact")
            data, count = execute_query(base)
            if data:
                results, total_count = data, count
        except Exception as e:
            print(f"Filter browse error: {e}")

    # 3d. Popular fallback
    if not results and not filters:
        try:
            base = supabase.table("products").select("*", count="exact")
            data, count = execute_query(base)
            if data:
                results, total_count = data, count
                is_fallback = True
        except Exception:
            pass

    # ── 4. Suggestions when no results ────────────────────────
    suggestions = []
    if not results and norm_query:
        suggestions = rec.build_suggestions(norm_query, top_searches)
        # If we still have no suggestions from history, try popular keyword list
        if not suggestions:
            try:
                sh_global = supabase.table("search_history").select("search_query").order("searched_at", desc=True).limit(100).execute().data
                global_kws = list({r["search_query"] for r in sh_global if r.get("search_query")})
                suggestions = rec.build_suggestions(norm_query, global_kws)
            except Exception:
                pass

    if not results:
        return jsonify({
            "results": [], "recommendations": [],
            "is_fallback": True, "fallback_query": raw_query,
            "total_count": 0,
            "suggestions": suggestions,
            "trending": [],
            "search_duration_ms": int((time.time() - t_start) * 1000)
        })

    # ── 5. Attach Confidence Scores ───────────────────────────
    results = rec.attach_confidence(matched_variant, results, personalization_ids)

    # ── 6. SVD Recommendations ────────────────────────────────
    target_id = results[0].get('product_id')
    recommendations = []

    if target_id and corr_matrix is not None and target_id in product_ids:
        try:
            idx = product_ids.index(target_id)
            similar_indices = corr_matrix[idx].argsort()[-9:-1][::-1]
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
            except Exception:
                pass

    # Attach confidence to recommendations too
    recommendations = rec.attach_confidence(matched_variant, recommendations, personalization_ids)

    # ── 7. Trending (lightweight, no cron needed) ─────────────
    trending = []
    if page == 1:   # only on first page to avoid redundant queries
        try:
            wl_all = supabase.table("wishlist").select("product_id").limit(200).execute().data
            rv_all = supabase.table("recently_viewed").select("product_id").order("viewed_at", desc=True).limit(200).execute().data
            trending = rec.compute_trending(wl_all, rv_all, [])[:10]
        except Exception as e:
            print(f"Trending error: {e}")

    duration_ms = int((time.time() - t_start) * 1000)
    print(f"[search] query='{raw_query}' norm='{norm_query}' results={total_count} duration={duration_ms}ms")

    return jsonify({
        "results":          results,
        "recommendations":  recommendations,
        "is_fallback":      is_fallback,
        "fallback_query":   raw_query if is_fallback else "",
        "total_count":      total_count,
        "suggestions":      suggestions,
        "trending":         trending,
        "search_duration_ms": duration_ms,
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

# ================================================================
# PHASE 6 – ADMIN DASHBOARD
# All routes below are new and do NOT modify any existing logic.
# ================================================================

import datetime
import csv
import io
import importer as imp

ADMIN_ROLES = ('admin', 'super_admin')

def get_admin_from_request():
    """Validates the JWT and checks that the user has an admin role.
    Returns (user_id, email) tuple on success, or None on failure."""
    auth_header = request.headers.get("Authorization")
    if not auth_header or not auth_header.startswith("Bearer "):
        return None
    token = auth_header.split(" ")[1]
    try:
        user_response = supabase.auth.get_user(token)
        if not (user_response and user_response.user):
            return None
        user = user_response.user
        # Check role in user_roles table
        role_res = supabase.table("user_roles").select("role").eq("user_id", user.id).single().execute()
        if not role_res.data or role_res.data.get("role") not in ADMIN_ROLES:
            return None
        return (user.id, user.email)
    except Exception as e:
        print(f"Admin auth error: {e}")
        return None


def log_audit(admin_id, admin_email, action, target_type=None, target_id=None, metadata=None):
    """Insert an audit log record. IP/UA captured from request headers."""
    try:
        ip = request.headers.get("X-Forwarded-For", request.remote_addr)
        ua = request.headers.get("User-Agent")
        supabase.table("audit_logs").insert({
            "admin_id": admin_id,
            "admin_email": admin_email,
            "action": action,
            "target_type": target_type,
            "target_id": str(target_id) if target_id else None,
            "metadata": metadata or {},
            "ip_address": ip[:200] if ip else None,
            "user_agent": ua[:500] if ua else None,
            "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat()
        }).execute()
    except Exception as e:
        print(f"Audit log error: {e}")


def admin_required(fn):
    """Decorator that protects a route — returns 403 if not admin."""
    from functools import wraps
    @wraps(fn)
    def wrapper(*args, **kwargs):
        admin = get_admin_from_request()
        if not admin:
            return jsonify({"error": "Forbidden"}), 403
        return fn(*args, admin=admin, **kwargs)
    return wrapper


# ── Dashboard Stats ──────────────────────────────────────────
@app.route("/admin/stats", methods=["GET"])
@admin_required
def admin_stats(admin):
    try:
        products_count = supabase.table("products").select("product_id", count="exact").execute().count
        wishlist_count = supabase.table("wishlist").select("id", count="exact").execute().count
        search_count = supabase.table("search_history").select("id", count="exact").execute().count
        viewed_count = supabase.table("recently_viewed").select("id", count="exact").execute().count

        # Users count from user_roles table
        roles_res = supabase.table("user_roles").select("user_id", count="exact").execute()
        users_count = roles_res.count or 0

        # Newest products
        newest_products = supabase.table("products").select("product_id,product_name,category,discounted_price,rating,img_link,created_at").order("created_at", desc=True).limit(5).execute().data

        # Latest searches (global, most recent)
        latest_searches = supabase.table("search_history").select("search_query,results_count,searched_at").order("searched_at", desc=True).limit(10).execute().data

        # Latest wishlist activity
        latest_wishlist = supabase.table("wishlist").select("product_id,user_id,created_at,products(product_name)").order("created_at", desc=True).limit(10).execute().data

        # Latest product views
        latest_views = supabase.table("recently_viewed").select("product_id,user_id,viewed_at,products(product_name)").order("viewed_at", desc=True).limit(10).execute().data

        return jsonify({
            "products_count": products_count,
            "wishlist_count": wishlist_count,
            "search_count": search_count,
            "viewed_count": viewed_count,
            "users_count": users_count,
            "newest_products": newest_products,
            "latest_searches": latest_searches,
            "latest_wishlist": latest_wishlist,
            "latest_views": latest_views
        })
    except Exception as e:
        print(f"Admin stats error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/admin/top", methods=["GET"])
@admin_required
def admin_top(admin):
    """Most wishlisted and most viewed products."""
    try:
        # Most wishlisted: count per product_id
        wishlist_raw = supabase.table("wishlist").select("product_id").execute().data
        wl_counts = {}
        for row in wishlist_raw:
            wl_counts[row["product_id"]] = wl_counts.get(row["product_id"], 0) + 1
        top_wl_id = max(wl_counts, key=wl_counts.get) if wl_counts else None

        # Most viewed
        viewed_raw = supabase.table("recently_viewed").select("product_id").execute().data
        v_counts = {}
        for row in viewed_raw:
            v_counts[row["product_id"]] = v_counts.get(row["product_id"], 0) + 1
        top_v_id = max(v_counts, key=v_counts.get) if v_counts else None

        most_wishlisted = None
        most_viewed = None
        if top_wl_id:
            res = supabase.table("products").select("*").eq("product_id", top_wl_id).single().execute()
            most_wishlisted = res.data
            if most_wishlisted:
                most_wishlisted["_count"] = wl_counts[top_wl_id]
        if top_v_id:
            res = supabase.table("products").select("*").eq("product_id", top_v_id).single().execute()
            most_viewed = res.data
            if most_viewed:
                most_viewed["_count"] = v_counts[top_v_id]

        return jsonify({"most_wishlisted": most_wishlisted, "most_viewed": most_viewed})
    except Exception as e:
        print(f"Admin top error: {e}")
        return jsonify({"error": str(e)}), 500


# ── Product CRUD ─────────────────────────────────────────────
@app.route("/admin/products", methods=["GET"])
@admin_required
def admin_list_products(admin):
    page = int(request.args.get("page", 1))
    limit = int(request.args.get("limit", 20))
    offset = (page - 1) * limit
    search = request.args.get("search", "").strip()
    category = request.args.get("category", "").strip()
    try:
        q = supabase.table("products").select("*", count="exact")
        if search:
            q = q.ilike("product_name", f"%{search}%")
        if category:
            q = q.ilike("category", f"%{category}%")
        res = q.order("created_at", desc=True).range(offset, offset + limit - 1).execute()
        return jsonify({"products": res.data, "total": res.count})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/admin/products", methods=["POST"])
@admin_required
def admin_create_product(admin):
    admin_id, admin_email = admin
    data = request.json or {}
    product_id = data.get("product_id", "").strip()
    product_name = data.get("product_name", "").strip()
    if not product_id or not product_name:
        return jsonify({"error": "product_id and product_name are required"}), 400
    try:
        # Check uniqueness
        existing = supabase.table("products").select("product_id").eq("product_id", product_id).execute()
        if existing.data:
            return jsonify({"error": "product_id already exists"}), 409
        # Sanitize numeric fields
        def safe_float(v):
            try: return float(v) if v not in (None, "", "null") else None
            except: return None
        def safe_int(v):
            try: return int(float(v)) if v not in (None, "", "null") else None
            except: return None

        record = {
            "product_id": product_id,
            "product_name": product_name,
            "category": data.get("category"),
            "discounted_price": safe_float(data.get("discounted_price")),
            "rating": safe_float(data.get("rating")),
            "rating_count": safe_int(data.get("rating_count")),
            "img_link": data.get("img_link"),
            "product_link": data.get("product_link"),
        }
        supabase.table("products").insert(record).execute()
        log_audit(admin_id, admin_email, "product_created", "product", product_id, {"product_name": product_name})
        return jsonify({"success": True}), 201
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/admin/products/<product_id>", methods=["PUT"])
@admin_required
def admin_update_product(admin, product_id):
    admin_id, admin_email = admin
    data = request.json or {}
    def safe_float(v):
        try: return float(v) if v not in (None, "", "null") else None
        except: return None
    def safe_int(v):
        try: return int(float(v)) if v not in (None, "", "null") else None
        except: return None
    try:
        # Fetch old values for audit
        old = supabase.table("products").select("*").eq("product_id", product_id).single().execute()
        updates = {
            "product_name": data.get("product_name"),
            "category": data.get("category"),
            "discounted_price": safe_float(data.get("discounted_price")),
            "rating": safe_float(data.get("rating")),
            "rating_count": safe_int(data.get("rating_count")),
            "img_link": data.get("img_link"),
            "product_link": data.get("product_link"),
        }
        updates = {k: v for k, v in updates.items() if v is not None}
        supabase.table("products").update(updates).eq("product_id", product_id).execute()
        log_audit(admin_id, admin_email, "product_edited", "product", product_id, {
            "old": old.data, "new": updates
        })
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/admin/products/<product_id>", methods=["DELETE"])
@admin_required
def admin_delete_product(admin, product_id):
    """Confirmation is enforced on the frontend. Backend performs a hard delete
    since the schema has no soft-delete column. Audit log captures the full record."""
    admin_id, admin_email = admin
    try:
        old = supabase.table("products").select("*").eq("product_id", product_id).single().execute()
        supabase.table("products").delete().eq("product_id", product_id).execute()
        log_audit(admin_id, admin_email, "product_deleted", "product", product_id, {"deleted_record": old.data})
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── Category Management ───────────────────────────────────────
@app.route("/admin/categories", methods=["GET"])
@admin_required
def admin_list_categories(admin):
    try:
        res = supabase.table("products").select("category").execute()
        cats = set()
        for row in res.data:
            if row.get("category"):
                base = row["category"].split("|")[0].strip()
                cats.add(base)
        return jsonify(sorted(cats))
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/admin/categories/rename", methods=["POST"])
@admin_required
def admin_rename_category(admin):
    admin_id, admin_email = admin
    data = request.json or {}
    old_name = (data.get("old_name") or "").strip()
    new_name = (data.get("new_name") or "").strip()
    if not old_name or not new_name:
        return jsonify({"error": "old_name and new_name required"}), 400
    try:
        # Count affected products (preview already done on frontend, this is the actual update)
        affected = supabase.table("products").select("product_id", count="exact").ilike("category", f"%{old_name}%").execute()
        # Use ilike update — replace old_name in category string
        res = supabase.table("products").select("product_id,category").ilike("category", f"%{old_name}%").execute()
        for p in res.data:
            new_cat = p["category"].replace(old_name, new_name)
            supabase.table("products").update({"category": new_cat}).eq("product_id", p["product_id"]).execute()
        log_audit(admin_id, admin_email, "category_renamed", "category", old_name, {
            "old_name": old_name, "new_name": new_name, "affected_count": affected.count
        })
        return jsonify({"success": True, "affected": affected.count})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/admin/categories/preview-rename", methods=["POST"])
@admin_required
def admin_preview_rename(admin):
    """Returns count of affected products before committing rename."""
    data = request.json or {}
    old_name = (data.get("old_name") or "").strip()
    if not old_name:
        return jsonify({"count": 0})
    try:
        res = supabase.table("products").select("product_id", count="exact").ilike("category", f"%{old_name}%").execute()
        return jsonify({"count": res.count})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/admin/categories", methods=["DELETE"])
@admin_required
def admin_delete_category(admin):
    admin_id, admin_email = admin
    data = request.json or {}
    name = (data.get("name") or "").strip()
    if not name:
        return jsonify({"error": "name required"}), 400
    try:
        in_use = supabase.table("products").select("product_id", count="exact").ilike("category", f"%{name}%").execute()
        if in_use.count and in_use.count > 0:
            return jsonify({"error": f"Category is used by {in_use.count} products. Delete or reassign them first."}), 409
        log_audit(admin_id, admin_email, "category_deleted", "category", name, {})
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── Bulk Import (Phase 8) ────────────────────────────────────────────
# Supports: CSV, Excel (.xlsx), JSON
# Import modes: insert_only | update | upsert | replace
# Duplicate strategies: product_id | product_name | both

@app.route("/admin/import/preview", methods=["POST"])
@admin_required
def admin_import_preview(admin):
    """Parse uploaded file (CSV/Excel/JSON) and return a preview summary WITHOUT inserting."""
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    f = request.files["file"]
    filename = f.filename or ""
    mode     = request.form.get("mode", "insert_only")
    strategy = request.form.get("strategy", "product_id")

    if mode not in imp.IMPORT_MODES:
        return jsonify({"error": f"Invalid mode. Use one of: {', '.join(imp.IMPORT_MODES)}"}), 400
    if strategy not in imp.MATCH_STRATEGIES:
        return jsonify({"error": f"Invalid strategy. Use one of: {', '.join(imp.MATCH_STRATEGIES)}"}), 400

    # Parse file
    rows, columns, parse_error = imp.parse_file(f, filename)
    if parse_error:
        return jsonify({"error": parse_error}), 400

    # Check required columns
    normalized_columns = {
        c.strip().replace("\ufeff", "").replace("ï»¿", "").replace("\u200b", "").lower() if c else ""
        for c in columns
    }
    missing = imp.REQUIRED_COLUMNS - normalized_columns
    if missing:
        return jsonify({"error": f"Missing required columns: {', '.join(missing)}"}), 400

    # Load existing products for duplicate check
    try:
        existing_ids, existing_names = imp.build_existing_sets(supabase, strategy)
    except Exception as e:
        return jsonify({"error": f"DB error fetching existing products: {e}"}), 500

    preview = imp.generate_preview(rows, existing_ids, existing_names, strategy, mode)
    preview["columns"] = columns
    preview["mode"]     = mode
    preview["strategy"] = strategy
    preview["filename"] = filename
    return jsonify(preview)


@app.route("/admin/import/confirm", methods=["POST"])
@admin_required
def admin_import_confirm(admin):
    """Execute bulk import after admin confirms the preview."""
    admin_id, admin_email = admin

    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    f = request.files["file"]
    filename   = f.filename or ""
    mode       = request.form.get("mode", "insert_only")
    strategy   = request.form.get("strategy", "product_id")
    chunk_size = int(request.form.get("chunk_size", imp.DEFAULT_CHUNK_SIZE))
    chunk_size = max(10, min(chunk_size, 1000))

    if mode not in imp.IMPORT_MODES:
        return jsonify({"error": "Invalid mode."}), 400
    if strategy not in imp.MATCH_STRATEGIES:
        return jsonify({"error": "Invalid strategy."}), 400

    rows, columns, parse_error = imp.parse_file(f, filename)
    if parse_error:
        return jsonify({"error": parse_error}), 400

    normalized_columns = {
        c.strip().replace("\ufeff", "").replace("ï»¿", "").replace("\u200b", "").lower() if c else ""
        for c in columns
    }

    missing = imp.REQUIRED_COLUMNS - normalized_columns
    if missing:
        return jsonify({"error": f"Missing required columns: {', '.join(missing)}"}), 400

    try:
        existing_ids, existing_names = imp.build_existing_sets(supabase, strategy)
    except Exception as e:
        return jsonify({"error": f"DB error: {e}"}), 500

    result = imp.execute_import(
        supabase, rows, existing_ids, existing_names,
        mode=mode, strategy=strategy, chunk_size=chunk_size
    )
    result.filename = filename

    log_audit(admin_id, admin_email, "csv_imported", "import", None, {
        "filename": filename, "mode": mode, "strategy": strategy,
        "total_rows": len(rows), "imported": result.imported,
        "updated": result.updated, "skipped": result.skipped,
        "errors": result.errors, "duration_s": result.duration_s,
    })

    try:
        supabase.table("import_sessions").insert({
            "admin_id":    admin_id,
            "admin_email": admin_email,
            "filename":    filename,
            "mode":        mode,
            "strategy":    strategy,
            "total_rows":  len(rows),
            "imported":    result.imported,
            "updated":     result.updated,
            "skipped":     result.skipped,
            "errors":      result.errors,
            "duration_s":  result.duration_s,
            "created_at":  datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }).execute()
    except Exception as e:
        print(f"[import] import_sessions insert error (non-fatal): {e}")

    return jsonify(result.as_dict())


@app.route("/admin/import/history", methods=["GET"])
@admin_required
def admin_import_history(admin):
    """Return paginated import session history."""
    page   = int(request.args.get("page", 1))
    limit  = int(request.args.get("limit", 20))
    offset = (page - 1) * limit
    try:
        res = (supabase.table("import_sessions")
               .select("*", count="exact")
               .order("created_at", desc=True)
               .range(offset, offset + limit - 1)
               .execute())
        return jsonify({"sessions": res.data, "total": res.count})
    except Exception as e:
        return jsonify({"sessions": [], "total": 0, "error": str(e)})




# ── Analytics ─────────────────────────────────────────────────
@app.route("/admin/analytics", methods=["GET"])
@admin_required
def admin_analytics(admin):
    try:
        res = supabase.table("products").select("category,rating,discounted_price").execute()
        rows = res.data

        cat_counts = {}
        cat_ratings = {}
        cat_prices = {}
        for r in rows:
            cat = (r.get("category") or "Unknown").split("|")[0].strip()
            cat_counts[cat] = cat_counts.get(cat, 0) + 1
            if r.get("rating"):
                cat_ratings.setdefault(cat, []).append(float(r["rating"]))
            if r.get("discounted_price"):
                cat_prices.setdefault(cat, []).append(float(r["discounted_price"]))

        top_cats = sorted(cat_counts.items(), key=lambda x: x[1], reverse=True)[:10]
        avg_rating = round(sum(float(r["rating"]) for r in rows if r.get("rating")) / max(sum(1 for r in rows if r.get("rating")), 1), 2)
        avg_price = round(sum(float(r["discounted_price"]) for r in rows if r.get("discounted_price")) / max(sum(1 for r in rows if r.get("discounted_price")), 1), 2)

        # Top 10 searched keywords from search_history
        sh_res = supabase.table("search_history").select("search_query").execute()
        kw_counts = {}
        for row in sh_res.data:
            q = (row.get("search_query") or "").strip().lower()
            if q:
                kw_counts[q] = kw_counts.get(q, 0) + 1
        top_keywords = sorted(kw_counts.items(), key=lambda x: x[1], reverse=True)[:10]

        # Recently imported
        recent_res = supabase.table("products").select("product_id,product_name,category,created_at").order("created_at", desc=True).limit(10).execute()

        return jsonify({
            "top_categories": [{"name": k, "count": v} for k, v in top_cats],
            "avg_rating": avg_rating,
            "avg_price": avg_price,
            "top_keywords": [{"keyword": k, "count": v} for k, v in top_keywords],
            "recently_imported": recent_res.data
        })
    except Exception as e:
        print(f"Analytics error: {e}")
        return jsonify({"error": str(e)}), 500


# ── Audit Logs ────────────────────────────────────────────────
@app.route("/admin/audit", methods=["GET"])
@admin_required
def admin_audit_logs(admin):
    page = int(request.args.get("page", 1))
    limit = int(request.args.get("limit", 20))
    offset = (page - 1) * limit
    try:
        res = supabase.table("audit_logs").select("*", count="exact").order("created_at", desc=True).range(offset, offset + limit - 1).execute()
        return jsonify({"logs": res.data, "total": res.count})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── Model Metadata / Retrain ──────────────────────────────────
@app.route("/admin/model", methods=["GET"])
@admin_required
def admin_model_info(admin):
    try:
        res = supabase.table("model_metadata").select("*").order("created_at", desc=True).limit(1).execute()
        return jsonify(res.data[0] if res.data else {})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/admin/retrain", methods=["POST"])
@admin_required
def admin_retrain(admin):
    """Retraining is a manual offline process. This endpoint logs the request
    and explains that retraining must be done server-side via train_model.py."""
    admin_id, admin_email = admin
    log_audit(admin_id, admin_email, "retrain_requested", "model", "svd_model", {})
    return jsonify({
        "success": False,
        "message": (
            "Retraining must be performed manually on the server. "
            "SSH into your Render instance and run: python train_model.py. "
            "Then redeploy the backend. Automatic retraining is intentionally disabled."
        )
    }), 200


# ── Check Own Role (used by AdminRoute guard on frontend) ─────
@app.route("/admin/me", methods=["GET", "OPTIONS"])
def admin_me():
    """Returns the current user's role. Any logged-in user may call this.
    Returns 401 for missing/invalid token.
    Returns 403 for authenticated non-admin users.
    Returns 200 with role details for admin/super_admin.
    """
    # Flask-CORS handles OPTIONS automatically but we include it in methods for clarity.
    if request.method == "OPTIONS":
        return jsonify({}), 200

    auth_header = request.headers.get("Authorization")
    if not auth_header or not auth_header.startswith("Bearer "):
        return jsonify({"authenticated": False, "role": None, "error": "Missing token"}), 401

    token = auth_header.split(" ")[1]
    try:
        user_response = supabase.auth.get_user(token)
        if not (user_response and user_response.user):
            return jsonify({"authenticated": False, "role": None, "error": "Invalid token"}), 401

        user = user_response.user
        role_res = supabase.table("user_roles").select("role").eq("user_id", user.id).execute()
        role = role_res.data[0]["role"] if role_res.data else "user"

        if role not in ADMIN_ROLES:
            return jsonify({"authenticated": True, "role": role, "error": "Forbidden"}), 403

        return jsonify({
            "authenticated": True,
            "role": role,
            "email": user.email,
            "user_id": user.id
        }), 200
    except Exception as e:
        print(f"admin/me error: {e}")
        return jsonify({"authenticated": False, "role": None, "error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)