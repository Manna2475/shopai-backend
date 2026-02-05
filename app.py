from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import pickle

app = Flask(__name__)
# Enable CORS so your React Frontend can access this API
CORS(app) 

# Load Model and Data once when app starts
print("⏳ Loading Model...")
with open('svd_model.pkl', 'rb') as f:
    model = pickle.load(f)
product_data = pd.read_pickle('product_data.pkl')
print("✅ Model Loaded!")

@app.route('/')
def home():
    return "The ShopAI API is Running!"

@app.route('/recommend', methods=['POST'])
def recommend():
    try:
        data = request.json
        user_id = data.get('user_id')

        if not user_id:
            return jsonify({"error": "User ID is required"}), 400

        # Get list of all products
        all_product_ids = product_data['product_id'].unique()

        # Predict ratings for all products
        predictions = []
        for pid in all_product_ids:
            pred = model.predict(user_id, pid)
            predictions.append((pid, pred.est))

        # Get top 5
        predictions.sort(key=lambda x: x[1], reverse=True)
        top_5 = predictions[:5]

        # Fetch product details
        results = []
        for pid, rating in top_5:
            # Get product info
            item = product_data[product_data['product_id'] == pid].iloc[0]
            results.append({
                "product_name": item['product_name'],
                "image": item['img_link'],
                "price": item['discounted_price'],
                "rating": round(rating, 2)
            })

        return jsonify(results)

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)