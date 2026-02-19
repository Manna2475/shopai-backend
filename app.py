import pickle
import numpy as np

# --- Load the Models (Put this at the top of app.py) ---
try:
    with open('content_model.pkl', 'rb') as f:
        content_data = pickle.load(f)
        nn_model = content_data['model']
        content_df = content_data['data']

    with open('collab_model.pkl', 'rb') as f:
        collab_data = pickle.load(f)
        item_factors = collab_data['item_factors']
        item_product_ids = list(collab_data['item_categories'])
except FileNotFoundError:
    print("Models not found. They will be generated during the Render build.")

# --- The Hybrid Recommendation Function ---
def get_recommendations(target_product_id, top_n=5):
    try:
        # 1. Get the index of the requested product
        item_idx_content = content_df[content_df['product_id'] == target_product_id].index[0]
        
        # 2. Content-Based: Find Nearest Neighbors
        # kneighbors returns distances and indices. We grab the first array of indices.
        distances, indices = nn_model.kneighbors(
            nn_model._fit_X[item_idx_content].reshape(1, -1), 
            n_neighbors=top_n + 1
        )
        content_recs = content_df.iloc[indices[0][1:]]['product_id'].tolist() # Skip the first one (itself)

        # 3. Collaborative: Find similar items using SVD dot product
        collab_recs = []
        if target_product_id in item_product_ids:
            item_idx_collab = item_product_ids.index(target_product_id)
            target_vector = item_factors[item_idx_collab]
            
            # Calculate similarity scores across all items
            scores = np.dot(item_factors, target_vector)
            
            # Get top indices, ignoring the item itself
            top_collab_indices = np.argsort(scores)[::-1][1:top_n+1]
            collab_recs = [item_product_ids[i] for i in top_collab_indices]

        # 4. Hybrid Output: Combine and remove duplicates
        combined_product_ids = list(dict.fromkeys(content_recs + collab_recs))[:top_n]
        
        # Fetch the actual names for the final output
        final_results = content_df[content_df['product_id'].isin(combined_product_ids)][['product_id', 'product_name']].to_dict('records')
        return final_results

    except Exception as e:
        return {"error": str(e)}