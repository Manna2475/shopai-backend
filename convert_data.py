import pandas as pd
import numpy as np

# ==========================================
# CONFIGURATION
# ==========================================
INPUT_FILE = 'amazon.csv'       
OUTPUT_FILE = 'ready_for_training.csv' 
INTERACTIONS_FILE = 'interactions.csv' # <--- NEW FILE FOR HYBRID

# ==========================================
# 1. LOAD DATA
# ==========================================
print(f"⏳ Loading {INPUT_FILE}...")
try:
    df = pd.read_csv(INPUT_FILE)
    print(f"✅ Loaded {len(df)} rows.")
except FileNotFoundError:
    print(f"❌ Error: {INPUT_FILE} not found. Rename your dataset to 'raw_data.csv'.")
    exit()

# ==========================================
# 2. CLEAN & MAP PRODUCT DATA
# ==========================================
final_df = pd.DataFrame()

# Mapping columns from your dataset
final_df['product_id'] = df['product_id']
final_df['product_name'] = df['product_name']
final_df['category'] = df['category']
final_df['about_product'] = df['about_product']
final_df['img_link'] = df['img_link']
final_df['product_link'] = df['product_link']

# Clean Prices (Remove '₹' and ',')
final_df['discounted_price'] = df['discounted_price'].astype(str).str.replace('₹', '').str.replace(',', '')
final_df['actual_price'] = df['actual_price'].astype(str).str.replace('₹', '').str.replace(',', '')

# Clean Ratings
final_df['rating'] = pd.to_numeric(df['rating'], errors='coerce').fillna(0)
final_df['rating_count'] = pd.to_numeric(df['rating_count'].astype(str).str.replace(',', ''), errors='coerce').fillna(0)

# Fill Missing Text
final_df['product_name'] = final_df['product_name'].fillna("Unknown Product")
final_df['category'] = final_df['category'].fillna("General")
final_df['about_product'] = final_df['about_product'].fillna("")

# Save Cleaned Product Data
print(f"💾 Saving cleaned product data to {OUTPUT_FILE}...")
final_df.to_csv(OUTPUT_FILE, index=False)

# ==========================================
# 3. PREPARE USER INTERACTIONS (CRITICAL STEP)
# ==========================================
print("👥 Processing User Data for Hybrid Filtering...")

# Create a temporary dataframe for interactions
interactions = df[['product_id', 'user_id', 'user_name']].dropna()

# FIX: The user_id column has comma-separated values (e.g., "AG3D..., AHRS...")
# We must split them into individual rows
interactions['user_id'] = interactions['user_id'].astype(str).str.split(',')

# Explode: Turn one row with 5 users into 5 rows with 1 user each
interactions_exploded = interactions.explode('user_id')

# Clean whitespace in IDs
interactions_exploded['user_id'] = interactions_exploded['user_id'].str.strip()

# Add a dummy rating of '1' (Implict Feedback: They bought/reviewed it)
interactions_exploded['interaction_score'] = 1 

# Save Interactions File
interactions_exploded = interactions_exploded[['user_id', 'product_id', 'interaction_score']]
interactions_exploded.to_csv(INTERACTIONS_FILE, index=False)

print(f"✅ Created '{INTERACTIONS_FILE}' with {len(interactions_exploded)} user-product pairs.")
print("🚀 Data Conversion Complete! Now run 'python train_model.py'.")