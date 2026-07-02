import os
import math
import pandas as pd
import numpy as np
from supabase import create_client, Client
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

SUPABASE_URL = os.environ.get("SUPABASE_URL")
SUPABASE_KEY = os.environ.get("SUPABASE_KEY")

if not SUPABASE_URL or not SUPABASE_KEY:
    print("Error: SUPABASE_URL or SUPABASE_KEY is missing in .env file.")
    exit(1)

supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

def clean_numeric(val, type_cast):
    """
    Cleans numeric strings (removes commas, currency symbols) and casts to the desired type.
    Returns None if the value is invalid, NaN, or empty.
    """
    if pd.isna(val) or val is None or str(val).strip() == '':
        return None
    # Remove commas and currency symbols
    val_str = str(val).replace(',', '').replace('₹', '').replace('$', '').strip()
    if not val_str:
        return None
    try:
        if type_cast == int:
            # Force conversion through float to safely handle cases like "24269.0"
            return int(float(val_str))
        return type_cast(val_str)
    except (ValueError, TypeError):
        return None

def sanitize_value(val, stats):
    """
    Recursively replaces NaN, inf, -inf, pandas.NA, NaT with None.
    Also casts numpy types to native Python types for JSON serialization.
    """
    if val is None:
        return None
        
    # Handle float infinity and NaNs
    if isinstance(val, (float, np.floating)):
        if math.isnan(val) or math.isinf(val):
            stats['none_conversions'] += 1
            return None
            
    # Handle pandas NA, NaT, numpy nan
    if pd.isna(val):
        stats['none_conversions'] += 1
        return None
        
    if isinstance(val, dict):
        return {k: sanitize_value(v, stats) for k, v in val.items()}
        
    if isinstance(val, list):
        return [sanitize_value(v, stats) for v in val]
        
    # Cast numpy types to native Python types
    if isinstance(val, (np.integer, np.int64, np.int32)):
        return int(val)
    if isinstance(val, (np.floating, np.float64, np.float32)):
        return float(val)
        
    return val

def migrate_data():
    try:
        print("Loading product_data.pkl...")
        df = pd.read_pickle("product_data.pkl")
        
        # Keep only columns that exist in our PostgreSQL schema
        schema_cols = ['product_id', 'product_name', 'category', 'discounted_price', 
                       'img_link', 'product_link', 'rating', 'rating_count']
        existing_cols = [c for c in schema_cols if c in df.columns]
        df = df[existing_cols]
        
        records = df.to_dict(orient="records")
        total = len(records)
        
        stats = {'none_conversions': 0}
        cleaned_records = []
        skipped_records = []
        
        print("Cleaning and sanitizing values for JSON serialization...")
        for record in records:
            # Skip if primary key is missing
            if pd.isna(record.get('product_id')) or not str(record.get('product_id')).strip():
                skipped_records.append({'record': record, 'reason': 'Missing or empty product_id'})
                continue
                
            # Clean generic NaNs and infs
            clean_rec = sanitize_value(record, stats)
            
            # Explicitly clean and cast numeric fields directly in the dict
            # This avoids Pandas' implicit column-wide casting to float64 when None exists
            if 'discounted_price' in clean_rec:
                clean_rec['discounted_price'] = clean_numeric(clean_rec['discounted_price'], float)
            if 'rating' in clean_rec:
                clean_rec['rating'] = clean_numeric(clean_rec['rating'], float)
            if 'rating_count' in clean_rec:
                clean_rec['rating_count'] = clean_numeric(clean_rec['rating_count'], int)
                
            cleaned_records.append(clean_rec)
            
        inserted_count = 0
        batch_size = 500
        total_valid = len(cleaned_records)
        
        print(f"Prepared {total_valid} valid records for insertion.")
        
        if total_valid > 0:
            first_rec = cleaned_records[0]
            print("\n=== Type Validation for First Record ===")
            print(f"rating_count: {first_rec.get('rating_count')} (Type: {type(first_rec.get('rating_count'))})")
            print(f"rating: {first_rec.get('rating')} (Type: {type(first_rec.get('rating'))})")
            print(f"discounted_price: {first_rec.get('discounted_price')} (Type: {type(first_rec.get('discounted_price'))})\n")
        
        for i in range(0, total_valid, batch_size):
            batch = cleaned_records[i:i+batch_size]
            try:
                response = supabase.table('products').upsert(batch).execute()
                inserted_count += len(batch)
                print(f"Inserted batch {i//batch_size + 1} ({len(batch)} records)")
            except Exception as batch_error:
                print(f"Error inserting batch {i//batch_size + 1}: {batch_error}")
                for rec in batch:
                    skipped_records.append({'record': rec, 'reason': f'Batch insert failed: {batch_error}'})
            
        print("\n=== Migration Summary ===")
        print(f"Total products processed: {total}")
        print(f"Values converted to None: {stats['none_conversions']}")
        print(f"Successfully inserted: {inserted_count}")
        print(f"Skipped records: {len(skipped_records)}")
        
        if skipped_records:
            print("\nReasons for skipped records:")
            reasons = {}
            for skipped in skipped_records:
                r = skipped['reason']
                reasons[r] = reasons.get(r, 0) + 1
            for r, count in reasons.items():
                print(f" - {r}: {count} records")
                
    except Exception as e:
        print(f"❌ Error during migration: {e}")

if __name__ == "__main__":
    migrate_data()
