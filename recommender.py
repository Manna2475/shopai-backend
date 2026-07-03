"""
recommender.py  –  Phase 7: Intelligent Hybrid Recommendation Engine
====================================================================
All recommendation intelligence lives here.
app.py imports helpers from this module only.
Nothing else in the project imports from here.

Designed to be forward-compatible with:
  - Sentence Transformers
  - Vector embeddings
  - Semantic search

Without requiring architectural changes when those are added.
"""

import re
import math
import difflib
from collections import defaultdict

# ─────────────────────────────────────────────────────────────
# 1. SYNONYM DICTIONARY
#    Maintainable flat map: alias → canonical term
#    All keys and values must be lowercase.
# ─────────────────────────────────────────────────────────────
SYNONYMS: dict[str, str] = {
    # Display / TV
    "tv":           "television",
    "tele":         "television",
    "led tv":       "television",
    "oled tv":      "television",
    "smart tv":     "television",
    "monitor":      "display",
    "screen":       "display",

    # Mobile
    "mobile":       "phone",
    "cellphone":    "phone",
    "cell phone":   "phone",
    "smartphone":   "phone",
    "handset":      "phone",
    "iphone":       "phone",
    "android":      "phone",

    # Audio
    "earphones":    "earbuds",
    "earpods":      "earbuds",
    "earpiece":     "earbuds",
    "in-ear":       "earbuds",
    "headphones":   "headset",
    "headset":      "headset",
    "buds":         "earbuds",
    "tws":          "earbuds",
    "speaker":      "speaker",
    "bluetooth speaker": "speaker",

    # Storage
    "pendrive":     "usb drive",
    "pen drive":    "usb drive",
    "flash drive":  "usb drive",
    "thumb drive":  "usb drive",
    "memory stick": "usb drive",
    "ssd":          "solid state drive",
    "hard drive":   "hdd",
    "hard disk":    "hdd",
    "harddisk":     "hdd",
    "external drive": "hard drive",

    # Networking
    "router":       "wifi router",
    "wifi":         "wifi router",
    "wi-fi":        "wifi router",
    "wireless router": "wifi router",
    "modem":        "wifi router",

    # Computers
    "laptop":       "laptop",
    "notebook":     "laptop",
    "netbook":      "laptop",
    "chromebook":   "laptop",
    "macbook":      "laptop",
    "ultrabook":    "laptop",
    "desktop":      "computer",
    "pc":           "computer",
    "workstation":  "computer",

    # Accessories
    "charger":      "charger",
    "adapter":      "charger",
    "power adapter":"charger",
    "cable":        "cable",
    "wire":         "cable",
    "cord":         "cable",
    "usb c":        "usb cable",
    "type c":       "usb cable",
    "lightning":    "usb cable",
    "powerbank":    "power bank",
    "power bank":   "power bank",
    "portable charger": "power bank",

    # Camera
    "cam":          "camera",
    "dslr":         "camera",
    "mirrorless":   "camera",
    "webcam":       "webcam",

    # Gaming
    "gamepad":      "controller",
    "joystick":     "controller",
    "gaming mouse": "mouse",

    # Household
    "fridge":       "refrigerator",
    "refrigerator": "refrigerator",
    "ac":           "air conditioner",
    "air conditioner": "air conditioner",
    "microwave":    "microwave oven",
    "geyser":       "water heater",
    "gyser":        "water heater",    # common misspelling
    "washing machine": "washing machine",
    "washer":       "washing machine",
}


# ─────────────────────────────────────────────────────────────
# 2. QUERY NORMALIZATION
# ─────────────────────────────────────────────────────────────
_PUNCT_RE = re.compile(r"[^\w\s]")
_SPACE_RE = re.compile(r"\s+")

# Simple plural → singular rules (covers most English product nouns)
_PLURAL_RULES = [
    (re.compile(r"ies$"),   "y"),
    (re.compile(r"ves$"),   "f"),
    (re.compile(r"sses$"),  "ss"),
    (re.compile(r"ses$"),   "s"),
    (re.compile(r"xes$"),   "x"),
    (re.compile(r"zes$"),   "z"),
    (re.compile(r"ches$"),  "ch"),
    (re.compile(r"shes$"),  "sh"),
    (re.compile(r"s$"),     ""),
]

def _depluralize(word: str) -> str:
    """Return singular form of a word (best-effort, no dictionary needed)."""
    for pattern, replacement in _PLURAL_RULES:
        if pattern.search(word):
            return pattern.sub(replacement, word)
    return word


def normalize_query(raw: str) -> str:
    """
    Full query normalization pipeline:
      1. Lowercase
      2. Strip punctuation
      3. Collapse whitespace
      4. Apply synonym expansion
      5. Depluralize individual tokens
    Returns the canonical query string.
    """
    q = raw.lower().strip()
    q = _PUNCT_RE.sub(" ", q)
    q = _SPACE_RE.sub(" ", q).strip()

    # Try full-phrase synonym first
    if q in SYNONYMS:
        return SYNONYMS[q]

    # Token-level synonym + depluralize
    tokens = q.split()
    normalized = []
    i = 0
    while i < len(tokens):
        # Try bigram synonym
        if i + 1 < len(tokens):
            bigram = f"{tokens[i]} {tokens[i+1]}"
            if bigram in SYNONYMS:
                normalized.append(SYNONYMS[bigram])
                i += 2
                continue
        word = tokens[i]
        word = SYNONYMS.get(word, word)       # synonym
        word = _depluralize(word)              # depluralise
        normalized.append(word)
        i += 1

    return " ".join(normalized)


def expand_query_variants(query: str) -> list[str]:
    """
    Return a list of query variants to try in order:
      [original_normalized, synonym_form, depluralised_tokens, ...]
    Deduplicated and ordered by specificity.
    """
    variants = []
    norm = normalize_query(query)
    if norm not in variants:
        variants.append(norm)

    # Also try the raw lowercased version in case normalization over-corrects
    raw_lower = query.lower().strip()
    if raw_lower not in variants:
        variants.append(raw_lower)

    # Individual tokens (helps with compound words like "laptop charger")
    for token in norm.split():
        if len(token) > 2 and token not in variants:
            variants.append(token)

    return variants


# ─────────────────────────────────────────────────────────────
# 3. TYPO TOLERANCE
# ─────────────────────────────────────────────────────────────

def _levenshtein(a: str, b: str) -> int:
    """Pure-Python Levenshtein distance (no external deps)."""
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        curr = [i + 1]
        for j, cb in enumerate(b):
            curr.append(min(prev[j + 1] + 1, curr[j] + 1, prev[j] + (ca != cb)))
        prev = curr
    return prev[-1]


def typo_similarity(a: str, b: str) -> float:
    """
    Returns 0–1 similarity score between two strings.
    Uses SequenceMatcher (fast) with Levenshtein fallback for short strings.
    """
    if not a or not b:
        return 0.0
    ratio = difflib.SequenceMatcher(None, a, b).ratio()
    return ratio


def query_is_typo_of(query: str, candidate: str, threshold: float = 0.72) -> bool:
    """True if query is likely a typo of the candidate word."""
    q, c = query.lower(), candidate.lower()
    if q == c:
        return True
    if len(q) < 3:
        return False
    return typo_similarity(q, c) >= threshold


def find_closest_products(query: str, all_products: list[dict], top_n: int = 5) -> list[dict]:
    """
    Given a query that returned zero results, find the closest products
    by fuzzy-matching the query against product_name tokens.
    Used for 'Did you mean…' suggestions.
    """
    q = query.lower()
    scored = []
    for p in all_products:
        name = (p.get("product_name") or "").lower()
        score = typo_similarity(q, name[:len(q) + 10])
        # Also check individual tokens
        for token in name.split():
            tok_score = typo_similarity(q, token)
            if tok_score > score:
                score = tok_score
        if score > 0.5:
            scored.append((score, p))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [p for _, p in scored[:top_n]]


# ─────────────────────────────────────────────────────────────
# 4. CONFIDENCE SCORE
# ─────────────────────────────────────────────────────────────

# Configurable weights — change here only, no code-level changes needed
SCORE_WEIGHTS = {
    "text_match":       0.40,   # how well the product name matches the query
    "rating":           0.20,   # normalized rating (0–5 → 0–1)
    "popularity":       0.20,   # log-normalized rating_count
    "category_match":   0.10,   # category keyword overlap
    "price_relevance":  0.10,   # price proximity to median (if available)
}

# Personalization boost weights (additive, applied after base score)
PERSONALIZATION_WEIGHTS = {
    "wishlist_boost":        8,
    "recently_viewed_boost": 6,
    "search_history_boost":  4,
}

_MAX_RATING_COUNT = 100_000   # for log normalization cap


def _text_match_score(query: str, product_name: str) -> float:
    """0–1 text similarity between query and product name."""
    if not query or not product_name:
        return 0.0
    q = query.lower()
    name = product_name.lower()

    # Exact match wins
    if q in name:
        return 1.0

    # Token overlap
    q_tokens = set(q.split())
    name_tokens = set(name.split())
    if not q_tokens:
        return 0.0
    overlap = q_tokens & name_tokens
    precision = len(overlap) / len(q_tokens)

    # Fuzzy fallback
    fuzzy = typo_similarity(q, name[:max(len(q) * 2, 30)])

    return max(precision, fuzzy)


def _category_match_score(query: str, category: str) -> float:
    """0–1 keyword overlap between query tokens and category string."""
    if not query or not category:
        return 0.0
    q_tokens = set(query.lower().split())
    cat = category.lower().replace("|", " ")
    cat_tokens = set(cat.split())
    if not q_tokens:
        return 0.0
    overlap = q_tokens & cat_tokens
    return min(len(overlap) / max(len(q_tokens), 1), 1.0)


def _popularity_score(rating_count) -> float:
    """Log-normalized popularity in 0–1 range."""
    try:
        rc = max(0, int(rating_count or 0))
        if rc == 0:
            return 0.0
        return min(math.log1p(rc) / math.log1p(_MAX_RATING_COUNT), 1.0)
    except Exception:
        return 0.0


def _rating_score(rating) -> float:
    """Normalize rating from 0–5 to 0–1."""
    try:
        r = float(rating or 0)
        return max(0.0, min(r / 5.0, 1.0))
    except Exception:
        return 0.0


def compute_confidence(
    query: str,
    product: dict,
    median_price: float = 0,
    personalization_ids: dict | None = None,
) -> int:
    """
    Compute a 0–100 confidence score for a product given the query.

    personalization_ids: {
        "wishlist": set of product_ids,
        "viewed":   set of product_ids,
        "searched": set of product_ids,
    }
    """
    pid = product.get("product_id", "")
    name = product.get("product_name", "")
    category = product.get("category", "")

    text   = _text_match_score(query, name)
    rating = _rating_score(product.get("rating"))
    pop    = _popularity_score(product.get("rating_count"))
    cat    = _category_match_score(query, category)

    # Price relevance: closer to median → higher score
    price_score = 0.5  # neutral default
    if median_price and median_price > 0:
        try:
            p = float(product.get("discounted_price") or 0)
            if p > 0:
                ratio = min(p, median_price) / max(p, median_price)
                price_score = ratio
        except Exception:
            pass

    w = SCORE_WEIGHTS
    base = (
        text   * w["text_match"]     +
        rating * w["rating"]         +
        pop    * w["popularity"]     +
        cat    * w["category_match"] +
        price_score * w["price_relevance"]
    )

    # Personalization boosts (additive, capped)
    boost = 0
    if personalization_ids:
        pw = PERSONALIZATION_WEIGHTS
        if pid in (personalization_ids.get("wishlist") or set()):
            boost += pw["wishlist_boost"]
        if pid in (personalization_ids.get("viewed") or set()):
            boost += pw["recently_viewed_boost"]
        if pid in (personalization_ids.get("searched") or set()):
            boost += pw["search_history_boost"]

    # Final score: base (0–1) * 100 + boost, capped at 99
    score = int(min(base * 100 + boost, 99))
    return max(score, 1)   # always at least 1


def attach_confidence(query: str, products: list[dict], personalization_ids: dict | None = None) -> list[dict]:
    """
    Attach a `confidence` field (1–99) to each product dict.
    Also sorts by confidence descending if personalization is available.
    Returns a new list (does NOT mutate originals).
    """
    if not products:
        return []

    # Compute median price across this result set for relative scoring
    prices = [float(p.get("discounted_price") or 0) for p in products if p.get("discounted_price")]
    prices.sort()
    median_price = prices[len(prices) // 2] if prices else 0

    result = []
    for p in products:
        copy = dict(p)
        copy["confidence"] = compute_confidence(query, p, median_price, personalization_ids)
        result.append(copy)

    # Re-rank by confidence when personalization data is available
    if personalization_ids:
        result.sort(key=lambda x: x["confidence"], reverse=True)

    return result


# ─────────────────────────────────────────────────────────────
# 5. TRENDING
# ─────────────────────────────────────────────────────────────

def compute_trending(wishlist_data: list[dict], viewed_data: list[dict], search_data: list[dict]) -> list[str]:
    """
    Compute trending product_ids from raw activity data.
    Returns a list of product_ids sorted by composite frequency score.

    wishlist_data:  [{"product_id": ...}, ...]
    viewed_data:    [{"product_id": ...}, ...]
    search_data is unused here (keyword-level only, no product_id)
    """
    wl_counts: dict[str, int] = defaultdict(int)
    for row in wishlist_data:
        pid = row.get("product_id")
        if pid:
            wl_counts[pid] += 3   # wishlist weighted 3×

    v_counts: dict[str, int] = defaultdict(int)
    for row in viewed_data:
        pid = row.get("product_id")
        if pid:
            v_counts[pid] += 1

    all_ids = set(wl_counts.keys()) | set(v_counts.keys())
    scored = {pid: wl_counts.get(pid, 0) + v_counts.get(pid, 0) for pid in all_ids}
    return sorted(scored.keys(), key=lambda x: scored[x], reverse=True)[:20]


# ─────────────────────────────────────────────────────────────
# 6. SEARCH SUGGESTIONS
# ─────────────────────────────────────────────────────────────

def build_suggestions(query: str, top_searches: list[str]) -> list[str]:
    """
    When a search returns nothing, generate Did-you-mean suggestions
    by fuzzy-matching against the corpus of known successful searches.
    Returns up to 5 suggestions, sorted by similarity.
    """
    if not query or not top_searches:
        return []
    q = query.lower()
    scored = []
    for s in top_searches:
        sim = typo_similarity(q, s.lower())
        if sim > 0.55 and s.lower() != q:
            scored.append((sim, s))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [s for _, s in scored[:5]]


# ─────────────────────────────────────────────────────────────
# 7. PERSONALIZATION CONTEXT LOADER
# ─────────────────────────────────────────────────────────────

def build_personalization_ids(wishlist_rows, viewed_rows, search_rows) -> dict:
    """
    Convert raw Supabase rows into lightweight sets for O(1) lookups.
    Call once per search request.
    """
    return {
        "wishlist": {r["product_id"] for r in wishlist_rows if r.get("product_id")},
        "viewed":   {r["product_id"] for r in viewed_rows if r.get("product_id")},
        "searched": {r.get("search_query", "").lower() for r in search_rows if r.get("search_query")},
    }


# ─────────────────────────────────────────────────────────────
# FUTURE EXTENSION HOOKS
# Replace these stubs with real implementations when ready.
# The rest of the codebase does NOT need to change.
# ─────────────────────────────────────────────────────────────

def embed_query(query: str):
    """
    Stub for future Sentence Transformer / embedding integration.
    When implemented, returns a vector embedding of the query.
    """
    return None  # pragma: no cover


def vector_search(query_embedding, top_k: int = 20) -> list[str]:
    """
    Stub for future pgvector / Supabase vector search integration.
    When implemented, returns a list of product_ids sorted by cosine similarity.
    """
    return []  # pragma: no cover
