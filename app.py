import sqlite3
from flask import Flask, jsonify, request
from flask_cors import CORS
import requests
import os
import json
import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification

app = Flask(__name__)
CORS(app)

# --- CONFIGURATION ---
CLIENT_SECRET_FILE = 'client_secret.json'
try:
    with open(CLIENT_SECRET_FILE, 'r') as f:
        client_config = json.load(f)['web']
    CLIENT_ID = client_config['client_id']
    CLIENT_SECRET = client_config['client_secret']
    TOKEN_URI = client_config['token_uri']
    # This MUST match the redirect_uri you use in the frontend and configure in Google Cloud Console.
    # It will be in the format: https://<your-extension-id>.chromiumapp.org/
    REDIRECT_URI = 'https://lnjjojhngogjkfedpaideejmmnkkepdj.chromiumapp.org/' # <-- IMPORTANT PLACEHOLDER
except FileNotFoundError:
    print(f"ERROR: {CLIENT_SECRET_FILE} not found. Authentication will fail.")
    CLIENT_ID, CLIENT_SECRET, TOKEN_URI, REDIRECT_URI = [None] * 4


# --- MODEL LOADING SECTION (Unchanged) ---
MODEL = None
TOKENIZER = None
LABEL_MAPPING = None
MODEL_PATH = './fine_tuned_model'

def load_model():
    """
    Loads the fine-tuned model, tokenizer, and label mapping from disk
    into memory when the Flask application starts.
    """
    global MODEL, TOKENIZER, LABEL_MAPPING

    if not os.path.exists(MODEL_PATH):
        print(f"⚠️ Warning: Model directory not found at '{MODEL_PATH}'. Prediction endpoint will not work.")
        return

    try:
        print("🚀 Loading model from disk...")
        MODEL = DistilBertForSequenceClassification.from_pretrained(MODEL_PATH)
        TOKENIZER = DistilBertTokenizer.from_pretrained(MODEL_PATH)
        with open(os.path.join(MODEL_PATH, 'label_mapping.json'), 'r') as f:
            label_map_str_keys = json.load(f)
            LABEL_MAPPING = {int(k): v for k, v in label_map_str_keys.items()}
        print("✅ Model loaded successfully.")
    except Exception as e:
        print(f"❌ Error loading model: {e}")

# --- DATABASE HELPER (Unchanged) ---
def get_db_connection():
    conn = sqlite3.connect('database.db')
    conn.row_factory = sqlite3.Row
    return conn

# --- USER AUTHENTICATION ENDPOINTS ---

@app.route('/auth/google', methods=['POST'])
def auth_google():
    """
    NEW: Exchanges an authorization code for an access token and a refresh token.
    This is the core of the new "Authorization Code Flow".
    """
    auth_code = request.json.get('code')
    if not auth_code:
        return jsonify({'status': 'error', 'message': 'Authorization code not provided'}), 400

    try:
        # Step 1: Exchange authorization code for tokens
        token_data = {
            'code': auth_code,
            'client_id': CLIENT_ID,
            'client_secret': CLIENT_SECRET,
            'redirect_uri': REDIRECT_URI,
            'grant_type': 'authorization_code'
        }
        response = requests.post(TOKEN_URI, data=token_data)
        response.raise_for_status()
        credentials = response.json()
        
        access_token = credentials['access_token']
        refresh_token = credentials.get('refresh_token') # Refresh token is only sent on the first exchange

        # Step 2: Get user info using the new access token
        user_info_response = requests.get(
            'https://www.googleapis.com/oauth2/v3/userinfo',
            headers={'Authorization': f'Bearer {access_token}'}
        )
        user_info_response.raise_for_status()
        user_info = user_info_response.json()

        user_id = user_info['sub']
        email = user_info.get('email')

        # Step 3: Store user and refresh token in the database
        conn = get_db_connection()
        user = conn.execute('SELECT id, refresh_token FROM users WHERE id = ?', (user_id,)).fetchone()

        if user is None:
            # New user
            conn.execute('INSERT INTO users (id, email, refresh_token) VALUES (?, ?, ?)',
                         (user_id, email, refresh_token))
        elif refresh_token and user['refresh_token'] != refresh_token:
            # User re-authorized, update their refresh token if a new one was provided
            conn.execute('UPDATE users SET refresh_token = ? WHERE id = ?', (refresh_token, user_id))
        
        conn.commit()
        conn.close()

        # Step 4: Return user info and the initial access token to the frontend
        return jsonify({
            'status': 'success',
            'user_id': user_id,
            'email': email,
            'access_token': access_token
        })

    except requests.exceptions.HTTPError as e:
        print(f"HTTP Error during token exchange: {e.response.text}")
        return jsonify({'status': 'error', 'message': 'Invalid code or configuration error'}), 401
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        return jsonify({'status': 'error', 'message': 'An internal error occurred'}), 500

@app.route('/auth/refresh', methods=['POST'])
def auth_refresh():
    """
    NEW: This endpoint generates a new access token using a stored refresh token.
    This will be called by the background script when its token expires.
    """
    user_id = request.json.get('user_id')
    if not user_id:
        return jsonify({'status': 'error', 'message': 'User ID not provided'}), 400

    conn = get_db_connection()
    user = conn.execute('SELECT refresh_token FROM users WHERE id = ?', (user_id,)).fetchone()
    conn.close()

    if not user or not user['refresh_token']:
        return jsonify({'status': 'error', 'message': 'No refresh token found for user. Please re-authenticate.'}), 401
    
    try:
        refresh_data = {
            'client_id': CLIENT_ID,
            'client_secret': CLIENT_SECRET,
            'refresh_token': user['refresh_token'],
            'grant_type': 'refresh_token'
        }
        response = requests.post(TOKEN_URI, data=refresh_data)
        response.raise_for_status()
        
        new_credentials = response.json()
        new_access_token = new_credentials['access_token']

        return jsonify({'status': 'success', 'access_token': new_access_token})

    except requests.exceptions.HTTPError as e:
        print(f"HTTP Error during token refresh: {e.response.text}")
        # This can happen if the user revokes access from their Google account
        return jsonify({'status': 'error', 'message': 'Could not refresh token. User may have revoked access.'}), 401
    except Exception as e:
        print(f"An unexpected error occurred during refresh: {e}")
        return jsonify({'status': 'error', 'message': 'An internal error occurred'}), 500


# --- CATEGORY MANAGEMENT & PREDICTION ENDPOINTS (Largely Unchanged) ---

@app.route('/categories', methods=['GET'])
def get_categories():
    user_id = request.args.get('user_id')
    if not user_id:
        return jsonify({'error': 'user_id is required'}), 400
    conn = get_db_connection()
    categories_cursor = conn.execute(
        'SELECT id, category_name, alert_on_new FROM categories WHERE user_id = ?',
        (user_id,)
    )
    categories = [dict(row) for row in categories_cursor.fetchall()]
    conn.close()
    return jsonify(categories)

@app.route('/categories', methods=['POST'])
def add_category():
    data = request.get_json()
    user_id = data.get('user_id')
    category_name = data.get('category_name')

    if not user_id or not category_name:
        return jsonify({'error': 'user_id and category_name are required'}), 400

    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            'INSERT INTO categories (user_id, category_name) VALUES (?, ?)',
            (user_id, category_name)
        )
        conn.commit()
        new_category_id = cursor.lastrowid
        conn.close()
        return jsonify({
            'id': new_category_id,
            'category_name': category_name,
            'alert_on_new': 0 
        }), 201
    except sqlite3.IntegrityError:
        conn.close()
        return jsonify({'error': 'Category with this name already exists for the user'}), 409

@app.route('/categories/<int:category_id>', methods=['DELETE'])
def delete_category(category_id):
    user_id = request.args.get('user_id')
    if not user_id:
        return jsonify({'error': 'user_id is required for authorization'}), 400

    conn = get_db_connection()
    category = conn.execute('SELECT * FROM categories WHERE id = ? AND user_id = ?', (category_id, user_id)).fetchone()
    if category is None:
        conn.close()
        return jsonify({'error': 'Category not found or you do not have permission to delete it'}), 404

    conn.execute('DELETE FROM categories WHERE id = ?', (category_id,))
    conn.commit()
    conn.close()
    return jsonify({'message': 'Category deleted successfully'}), 200

@app.route('/categories/<int:category_id>/toggle-alert', methods=['PUT'])
def toggle_alert(category_id):
    user_id = request.args.get('user_id')
    if not user_id:
        return jsonify({'error': 'user_id is required for authorization'}), 400

    conn = get_db_connection()
    category = conn.execute(
        'SELECT alert_on_new FROM categories WHERE id = ? AND user_id = ?',
        (category_id, user_id)
    ).fetchone()

    if category is None:
        conn.close()
        return jsonify({'error': 'Category not found or permission denied'}), 404

    new_status = not category['alert_on_new']
    conn.execute(
        'UPDATE categories SET alert_on_new = ? WHERE id = ?',
        (new_status, category_id)
    )
    conn.commit()
    conn.close()

    return jsonify({
        'message': 'Alert status updated successfully',
        'new_status': new_status
    }), 200

@app.route('/label-email', methods=['POST'])
def label_email():
    data = request.get_json()
    user_id = data.get('user_id')
    email_id = data.get('email_id')
    category_id = data.get('category_id')
    anonymized_text = data.get('anonymized_text')
    sender = data.get('sender')

    if not all([user_id, email_id, category_id, anonymized_text, sender]):
        return jsonify({'error': 'Missing required fields'}), 400

    conn = get_db_connection()
    try:
        conn.execute(
            'INSERT INTO labeled_emails (user_id, email_id, category_id, anonymized_text, sender) VALUES (?, ?, ?, ?, ?)',
            (user_id, email_id, category_id, anonymized_text, sender)
        )
        conn.commit()
        conn.close()
        return jsonify({'message': 'Email labeled successfully'}), 201
    except sqlite3.IntegrityError:
        conn.close()
        return jsonify({'error': 'This email has already been labeled by the user'}), 409

@app.route('/predict-category', methods=['POST'])
def predict_category():
    if MODEL is None or TOKENIZER is None or LABEL_MAPPING is None:
        return jsonify({'error': 'Model is not loaded on the server. Please check server logs.'}), 503

    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({'error': 'Request must contain a "text" field'}), 400

    email_text = data['text']
    inputs = TOKENIZER(email_text, return_tensors='pt', truncation=True, padding=True, max_length=512)

    with torch.no_grad():
        outputs = MODEL(**inputs)
        logits = outputs.logits
        predicted_class_id = torch.argmax(logits, dim=1).item()

    predicted_category = LABEL_MAPPING.get(predicted_class_id, "Unknown")
    return jsonify({'predicted_category': predicted_category})

if __name__ == '__main__':
    load_model()
    app.run(debug=True)