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
        item_asins = list(collab_data['item_categories'])
except FileNotFoundError:
    print("Models not found. They will be generated during the Render build.")

# --- The Hybrid Recommendation Function ---
def get_recommendations(product_asin, top_n=5):
    try:
        # 1. Get the index of the requested product
        item_idx_content = content_df[content_df['asin'] == product_asin].index[0]
        
        # 2. Content-Based: Find Nearest Neighbors
        # kneighbors returns distances and indices. We grab the first array of indices.
        distances, indices = nn_model.kneighbors(
            nn_model._fit_X[item_idx_content].reshape(1, -1), 
            n_neighbors=top_n + 1
        )
        content_recs = content_df.iloc[indices[0][1:]]['asin'].tolist() # Skip the first one (itself)

        # 3. Collaborative: Find similar items using SVD dot product
        collab_recs = []
        if product_asin in item_asins:
            item_idx_collab = item_asins.index(product_asin)
            target_vector = item_factors[item_idx_collab]
            
            # Calculate similarity scores across all items
            scores = np.dot(item_factors, target_vector)
            
            # Get top indices, ignoring the item itself
            top_collab_indices = np.argsort(scores)[::-1][1:top_n+1]
            collab_recs = [item_asins[i] for i in top_collab_indices]

        # 4. Hybrid Output: Combine and remove duplicates
        combined_asins = list(dict.fromkeys(content_recs + collab_recs))[:top_n]
        
        # Fetch the actual titles for the final output
        final_results = content_df[content_df['asin'].isin(combined_asins)][['asin', 'title']].to_dict('records')
        return final_results

    except Exception as e:
        return {"error": str(e)}