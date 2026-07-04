"""
importer.py  –  Phase 8: Scalable Product Catalog & Bulk Import Pipeline
=========================================================================
All import intelligence lives here.
app.py imports helpers from this module only.

Supports:
  - CSV (.csv)
  - Excel (.xlsx, .xls)
  - JSON  (.json)

Import modes:
  - insert_only  – skip existing products
  - update       – update existing, skip new
  - upsert       – update existing, insert new
  - replace      – delete & re-insert existing

Duplicate matching strategies:
  - product_id   (default)
  - product_name
  - both         (product_id OR product_name)
"""

import io
import re
import json
import math
import datetime
from typing import Iterator

# ─────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────
REQUIRED_COLUMNS = {"product_id", "product_name"}

OPTIONAL_COLUMNS = {
    "category", "discounted_price", "actual_price",
    "rating", "rating_count", "about_product",
    "img_link", "product_link",
}

# Validation bounds
PRICE_MIN, PRICE_MAX       = 0, 10_000_000
RATING_MIN, RATING_MAX     = 0.0, 5.0
NAME_MAX_LEN               = 1000
IMG_URL_PATTERN            = re.compile(
    r"^https?://[^\s/$.?#].[^\s]*$", re.IGNORECASE
)

# Supported import modes
IMPORT_MODES = {"insert_only", "update", "upsert", "replace"}

# Duplicate matching strategies
MATCH_STRATEGIES = {"product_id", "product_name", "both"}

# Default chunk size for batch inserts
DEFAULT_CHUNK_SIZE = 250


# ─────────────────────────────────────────────────────────────
# 1. FILE PARSING  (streaming-safe for large files)
# ─────────────────────────────────────────────────────────────

def parse_file(file_obj, filename: str) -> tuple[list[dict], list[str], str | None]:
    """
    Parse an uploaded file into a list of row dicts.

    Returns:
        (rows, column_names, error_message)
        error_message is None on success.

    Supports: .csv  .xlsx  .xls  .json
    Memory strategy: reads into StringIO/BytesIO only once.
    """
    name_lower = (filename or "").lower()

    try:
        if name_lower.endswith(".csv"):
            return _parse_csv(file_obj)
        elif name_lower.endswith((".xlsx", ".xls")):
            return _parse_excel(file_obj)
        elif name_lower.endswith(".json"):
            return _parse_json(file_obj)
        else:
            return [], [], f"Unsupported file format: {filename}. Please use .csv, .xlsx, or .json"
    except Exception as e:
        return [], [], f"File parse error: {str(e)}"


def _parse_csv(file_obj) -> tuple[list[dict], list[str], str | None]:
    import csv

    content = file_obj.read()

    if isinstance(content, bytes):
        # Remove UTF-8 BOM automatically
        content = content.decode("utf-8-sig", errors="replace")

    reader = csv.DictReader(io.StringIO(content))

    # Normalize headers
    reader.fieldnames = [
        h.strip().replace("\ufeff", "").replace("ï»¿", "").replace("\u200b", "").lower() if h else ""
        for h in (reader.fieldnames or [])
    ]

    rows = []

    for row in reader:
        cleaned = {}

        for k, v in row.items():
            key = k.strip().replace("\ufeff", "").replace("ï»¿", "").replace("\u200b", "").lower() if k else ""
            cleaned[key] = v.strip() if isinstance(v, str) else v

        rows.append(cleaned)

    columns = reader.fieldnames

    return rows, columns, None


def _parse_excel(file_obj) -> tuple[list[dict], list[str], str | None]:
    try:
        import openpyxl
    except ImportError:
        return [], [], "openpyxl not installed. Add 'openpyxl' to requirements.txt"

    content = file_obj.read()
    wb = openpyxl.load_workbook(io.BytesIO(content), read_only=True, data_only=True)
    ws = wb.active
    rows_iter = ws.iter_rows(values_only=True)

    header = [str(c).strip() if c is not None else "" for c in next(rows_iter, [])]
    if not header:
        return [], [], "Excel file appears to be empty."

    rows = []
    for raw_row in rows_iter:
        row_dict = {}
        for i, col in enumerate(header):
            val = raw_row[i] if i < len(raw_row) else None
            row_dict[col] = str(val).strip() if val is not None else ""
        rows.append(row_dict)

    wb.close()
    return rows, header, None


def _parse_json(file_obj) -> tuple[list[dict], list[str], str | None]:
    content = file_obj.read()
    if isinstance(content, bytes):
        content = content.decode("utf-8", errors="replace")
    data = json.loads(content)

    if isinstance(data, list):
        rows = [dict(r) for r in data if isinstance(r, dict)]
    elif isinstance(data, dict) and "products" in data:
        rows = [dict(r) for r in data["products"] if isinstance(r, dict)]
    else:
        return [], [], "JSON must be an array of product objects, or {\"products\": [...]}"

    columns = list(rows[0].keys()) if rows else []
    # Normalize all values to strings for uniform processing
    normalized = []
    for row in rows:
        normalized.append({k: str(v).strip() if v is not None else "" for k, v in row.items()})
    return normalized, columns, None


# ─────────────────────────────────────────────────────────────
# 2. VALIDATION
# ─────────────────────────────────────────────────────────────

def _safe_float(v) -> float | None:
    try:
        return float(str(v).replace(",", "").replace("₹", "").strip()) if v not in (None, "", "null", "N/A") else None
    except (ValueError, TypeError):
        return None


def _safe_int(v) -> int | None:
    try:
        return int(float(str(v).replace(",", "").strip())) if v not in (None, "", "null", "N/A") else None
    except (ValueError, TypeError):
        return None


def _validate_url(url: str | None) -> str | None:
    """Returns the URL if valid, None if invalid (ignored gracefully)."""
    if not url or not url.strip():
        return None
    url = url.strip()
    if IMG_URL_PATTERN.match(url):
        return url
    return None   # Invalid URL → silently drop


def validate_row(row: dict, row_num: int) -> tuple[dict | None, list[str]]:
    """
    Validate a single row.

    Returns:
        (clean_record, reasons)
        clean_record is None if the row should be rejected entirely.
        reasons lists all validation failures.
    """
    reasons = []

    product_id   = str(row.get("product_id") or "").strip()
    product_name = str(row.get("product_name") or "").strip()

    if not product_id:
        reasons.append(f"Row {row_num}: missing product_id")
    if not product_name:
        reasons.append(f"Row {row_num}: missing product_name")
    if reasons:
        return None, reasons

    if len(product_name) > NAME_MAX_LEN:
        product_name = product_name[:NAME_MAX_LEN]

    price  = _safe_float(row.get("discounted_price"))
    rating = _safe_float(row.get("rating"))
    rating_count = _safe_int(row.get("rating_count"))

    if price is not None and not (PRICE_MIN <= price <= PRICE_MAX):
        reasons.append(f"Row {row_num}: price {price} out of range")
        price = None

    if rating is not None and not (RATING_MIN <= rating <= RATING_MAX):
        reasons.append(f"Row {row_num}: rating {rating} out of range (0–5)")
        rating = None

    if rating_count is not None and rating_count < 0:
        rating_count = None

    img_link     = _validate_url(row.get("img_link"))
    product_link = _validate_url(row.get("product_link"))
    category     = str(row.get("category") or "").strip() or None

    record = {
        "product_id":       product_id,
        "product_name":     product_name,
        "category":         category,
        "discounted_price": price,
        "rating":           rating,
        "rating_count":     rating_count,
        "img_link":         img_link,
        "product_link":     product_link,
    }
    return record, reasons   # reasons may have warnings but record is still valid


# ─────────────────────────────────────────────────────────────
# 3. DUPLICATE DETECTION
# ─────────────────────────────────────────────────────────────

def build_existing_sets(supabase, strategy: str = "product_id") -> tuple[set, set]:
    """
    Fetch existing product_ids and/or product_names from DB.
    Returns (existing_ids, existing_names).
    Uses a single paginated fetch to avoid timeouts on large catalogs.
    """
    existing_ids   = set()
    existing_names = set()

    if strategy in ("product_id", "both"):
        page = 0
        while True:
            res = (supabase.table("products")
                   .select("product_id")
                   .range(page * 1000, (page + 1) * 1000 - 1)
                   .execute())
            if not res.data:
                break
            for r in res.data:
                existing_ids.add(r["product_id"])
            if len(res.data) < 1000:
                break
            page += 1

    if strategy in ("product_name", "both"):
        page = 0
        while True:
            res = (supabase.table("products")
                   .select("product_name")
                   .range(page * 1000, (page + 1) * 1000 - 1)
                   .execute())
            if not res.data:
                break
            for r in res.data:
                existing_names.add(r["product_name"].strip().lower())
            if len(res.data) < 1000:
                break
            page += 1

    return existing_ids, existing_names


def is_duplicate(record: dict,
                 existing_ids: set,
                 existing_names: set,
                 seen_ids_csv: set,
                 seen_names_csv: set,
                 strategy: str = "product_id") -> str | None:
    """
    Returns a human-readable reason string if the record is a duplicate,
    or None if it is not a duplicate.
    """
    pid  = record["product_id"]
    name = record["product_name"].strip().lower()

    if strategy in ("product_id", "both"):
        if pid in existing_ids:
            return f"product_id '{pid}' already in database"
        if pid in seen_ids_csv:
            return f"product_id '{pid}' duplicated within file"

    if strategy in ("product_name", "both"):
        if name in existing_names:
            return f"product_name already in database"
        if name in seen_names_csv:
            return f"product_name duplicated within file"

    return None


# ─────────────────────────────────────────────────────────────
# 4. PREVIEW  (no DB writes)
# ─────────────────────────────────────────────────────────────

def generate_preview(rows: list[dict],
                     existing_ids: set,
                     existing_names: set,
                     strategy: str = "product_id",
                     mode: str = "insert_only") -> dict:
    """
    Analyse the file rows and return a preview summary.
    Does NOT insert anything.
    """
    total       = len(rows)
    valid       = []
    duplicates_db  = []
    duplicates_csv = []
    invalid     = []
    invalid_reasons = []

    seen_ids_csv   = set()
    seen_names_csv = set()

    for i, row in enumerate(rows):
        row_num = i + 2  # 1-indexed + header

        record, reasons = validate_row(row, row_num)
        if record is None:
            invalid.append(row_num)
            invalid_reasons.extend(reasons)
            continue

        dup_reason = is_duplicate(record, existing_ids, existing_names,
                                  seen_ids_csv, seen_names_csv, strategy)

        if dup_reason:
            if "database" in dup_reason:
                # In upsert/update mode these are not really skipped
                if mode in ("upsert", "update", "replace"):
                    # Count as "will update"
                    valid.append(record)
                else:
                    duplicates_db.append(record["product_id"])
            else:
                duplicates_csv.append(record["product_id"])
        else:
            valid.append(record)

        seen_ids_csv.add(record["product_id"])
        seen_names_csv.add(record["product_name"].strip().lower())

    return {
        "total_rows":       total,
        "valid_rows":       len(valid),
        "duplicate_db_rows":  len(duplicates_db),
        "duplicate_csv_rows": len(duplicates_csv),
        "invalid_rows":     len(invalid),
        "invalid_row_numbers": invalid[:20],
        "invalid_reasons":  invalid_reasons[:20],
        "estimated_import": len(valid),
        "sample":           valid[:5],
    }


# ─────────────────────────────────────────────────────────────
# 5. IMPORT EXECUTION  (chunked, rollback-safe)
# ─────────────────────────────────────────────────────────────

class ImportResult:
    """Accumulates import statistics and per-row error reasons."""
    __slots__ = ("imported", "updated", "skipped", "errors", "error_log", "duration_s", "filename")

    def __init__(self, filename: str = ""):
        self.imported   = 0
        self.updated    = 0
        self.skipped    = 0
        self.errors     = 0
        self.error_log  = []   # list of {"row": int, "reason": str}
        self.duration_s = 0.0
        self.filename   = filename

    def as_dict(self) -> dict:
        return {
            "imported":   self.imported,
            "updated":    self.updated,
            "skipped":    self.skipped,
            "errors":     self.errors,
            "error_log":  self.error_log[:50],  # cap to 50 entries in response
            "duration_s": round(self.duration_s, 2),
            "filename":   self.filename,
        }


def execute_import(supabase,
                   rows: list[dict],
                   existing_ids: set,
                   existing_names: set,
                   mode: str = "insert_only",
                   strategy: str = "product_id",
                   chunk_size: int = DEFAULT_CHUNK_SIZE) -> ImportResult:
    """
    Execute the actual import.

    mode:
      insert_only  – skip existing products (safest)
      update       – update existing only, skip new
      upsert       – update existing + insert new
      replace      – delete existing then insert fresh

    Rollback protection:
      Each chunk is independent. A failed chunk is logged but doesn't
      prevent other chunks from succeeding (already-imported data stays valid).

    Returns: ImportResult
    """
    import time
    result = ImportResult()
    t_start = time.time()

    seen_ids_csv   = set()
    seen_names_csv = set()
    to_insert      = []
    to_update      = []

    for i, row in enumerate(rows):
        row_num = i + 2

        record, reasons = validate_row(row, row_num)
        if record is None:
            result.skipped += 1
            for r in reasons:
                result.error_log.append({"row": row_num, "reason": r})
            continue

        dup_reason = is_duplicate(record, existing_ids, existing_names,
                                  seen_ids_csv, seen_names_csv, strategy)

        if dup_reason and "database" in dup_reason:
            if mode == "insert_only":
                result.skipped += 1
                continue
            elif mode in ("update", "upsert", "replace"):
                to_update.append(record)
            # 'both' handled below
        elif dup_reason and "file" in dup_reason:
            result.skipped += 1
            continue
        else:
            if mode == "update":
                result.skipped += 1
                continue
            to_insert.append(record)

        seen_ids_csv.add(record["product_id"])
        seen_names_csv.add(record["product_name"].strip().lower())

    # ── Inserts ───────────────────────────────────────────
    for i in range(0, len(to_insert), chunk_size):
        chunk = to_insert[i:i + chunk_size]
        try:
            supabase.table("products").insert(chunk).execute()
            result.imported += len(chunk)
        except Exception as e:
            print(f"[importer] Insert chunk {i} error: {e}")
            # Retry one-by-one to salvage the chunk
            for record in chunk:
                try:
                    supabase.table("products").insert(record).execute()
                    result.imported += 1
                except Exception as row_err:
                    result.errors += 1
                    result.error_log.append({
                        "row": record.get("product_id", "?"),
                        "reason": str(row_err)[:200]
                    })

    # ── Updates / Upserts ─────────────────────────────────
    for i in range(0, len(to_update), chunk_size):
        chunk = to_update[i:i + chunk_size]
        for record in chunk:
            pid = record["product_id"]
            try:
                if mode == "replace":
                    supabase.table("products").delete().eq("product_id", pid).execute()
                    supabase.table("products").insert(record).execute()
                else:
                    updates = {k: v for k, v in record.items()
                               if k != "product_id" and v is not None}
                    supabase.table("products").update(updates).eq("product_id", pid).execute()
                result.updated += 1
            except Exception as e:
                result.errors += 1
                result.error_log.append({"row": pid, "reason": str(e)[:200]})

    result.duration_s = time.time() - t_start
    return result


# ─────────────────────────────────────────────────────────────
# 6. IMPORT REPORT  (downloadable)
# ─────────────────────────────────────────────────────────────

def generate_report_csv(result: ImportResult, filename: str, mode: str, strategy: str) -> str:
    """
    Generate a downloadable CSV import report.
    Returns the report as a plain string.
    """
    lines = [
        "ShopAI Import Report",
        f"File: {filename}",
        f"Mode: {mode}",
        f"Strategy: {strategy}",
        f"Date: {datetime.datetime.utcnow().isoformat()}Z",
        f"Duration: {result.duration_s:.2f}s",
        "",
        "Summary",
        f"Imported,{result.imported}",
        f"Updated,{result.updated}",
        f"Skipped,{result.skipped}",
        f"Errors,{result.errors}",
        "",
    ]

    if result.error_log:
        lines.append("Errors/Warnings")
        lines.append("Row/ID,Reason")
        for entry in result.error_log:
            row_val = str(entry.get("row", "?")).replace(",", " ")
            reason  = str(entry.get("reason", "")).replace(",", " ")
            lines.append(f"{row_val},{reason}")

    return "\n".join(lines)
