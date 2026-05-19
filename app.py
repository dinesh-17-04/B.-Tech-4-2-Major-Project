from flask import Flask, request, send_file, jsonify
from flask_cors import CORS
import tensorflow as tf
import numpy as np
from PIL import Image
import pickle
from gtts import gTTS
from deep_translator import GoogleTranslator
import os
import uuid

import database as db

# =====================================================================
# FLASK SETUP
# =====================================================================
app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "dev-secret-change-in-production")
CORS(app, supports_credentials=True)  # Enable CORS for React frontend

# Initialize SQLite database (users + sessions)
db.init_db()
print("Database initialized.")

UPLOAD_FOLDER = "static"
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# Allowed file extensions
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'webp'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# =====================================================================
# 1. LOAD TOKENIZER (SAME AS GRADIO)
# =====================================================================
with open("tokenizer.pickle", "rb") as handle:
    tokenizer = pickle.load(handle)

print("Tokenizer loaded!")

# =====================================================================
# 2. CONSTANTS (EXACTLY SAME)
# =====================================================================
embedding_dim = 256
units = 512
vocab_size = 5001
max_length = 31
feature_dim = 2048

# =====================================================================
# 3. INCEPTION FEATURE EXTRACTOR (EXACTLY SAME)
# =====================================================================
inception = tf.keras.applications.InceptionV3(include_top=False, weights="imagenet")
image_features_extract_model = tf.keras.Model(inception.input, inception.layers[-1].output)

def load_image_flask(path):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, (299, 299))
    img = tf.keras.applications.inception_v3.preprocess_input(img)
    return img

def extract_features(path):
    img = load_image_flask(path)
    img = tf.expand_dims(img, 0)
    features = image_features_extract_model(img)            # (1,8,8,2048)
    features = tf.reshape(features, (1, 64, feature_dim))   # (1,64,2048)
    return features

# =====================================================================
# 4. MODEL DEFINITIONS (EXACT GRADIO CODE)
# =====================================================================
class Encoder(tf.keras.Model):
    def __init__(self, embed_dim):
        super(Encoder, self).__init__()
        self.dense = tf.keras.layers.Dense(embed_dim)

    def call(self, features):
        features = self.dense(features)
        features = tf.keras.activations.relu(features)
        return features

class Attention_model(tf.keras.Model):
    def __init__(self, units):
        super(Attention_model, self).__init__()
        self.W1 = tf.keras.layers.Dense(units)
        self.W2 = tf.keras.layers.Dense(units)
        self.V = tf.keras.layers.Dense(1)

    def call(self, features, hidden):
        hidden_with_time_axis = hidden[:, tf.newaxis]
        score = tf.nn.tanh(self.W1(features) + self.W2(hidden_with_time_axis))
        attention_weights = tf.nn.softmax(self.V(score), axis=1)
        context_vector = attention_weights * features
        context_vector = tf.reduce_sum(context_vector, axis=1)
        return context_vector, attention_weights

class Decoder(tf.keras.Model):
    def __init__(self, embed_dim, units, vocab_size):
        super(Decoder, self).__init__()
        self.units = units
        self.attention = Attention_model(units)
        self.embed = tf.keras.layers.Embedding(vocab_size, embed_dim)
        self.gru = tf.keras.layers.GRU(
            units,
            return_sequences=True,
            return_state=True,
            recurrent_initializer="glorot_uniform"
        )
        self.d1 = tf.keras.layers.Dense(units)
        self.d2 = tf.keras.layers.Dense(vocab_size)

    def call(self, x, features, hidden):
        context_vector, attention_weights = self.attention(features, hidden)
        embed = self.embed(x)
        embed = tf.concat([tf.expand_dims(context_vector, 1), embed], axis=-1)

        output, state = self.gru(embed)
        output = self.d1(output)
        output = tf.reshape(output, (-1, output.shape[2]))
        output = self.d2(output)

        return output, state, attention_weights

    def init_state(self, batch_size):
        return tf.zeros((batch_size, self.units))

# =====================================================================
# 5. LOAD MODELS (BUILD EXACTLY SAME AS GRADIO)
# =====================================================================
encoder = Encoder(embedding_dim)
decoder = Decoder(embedding_dim, units, vocab_size)

# Build models
dummy_features = tf.random.normal((1, 64, feature_dim))
_ = encoder(dummy_features)

dummy_features_encoded = tf.random.normal((1, 64, embedding_dim))
dummy_hidden = tf.zeros((1, units))
import caption_hf as predicts
dummy_word = tf.constant([[1]])
_ = decoder(dummy_word, dummy_features_encoded, dummy_hidden)

# Load weights
encoder.load_weights("outputs_encoder.weights.h5")
decoder.load_weights("outputs_decoder.weights.h5")
print("Encoder & Decoder weights loaded successfully!")

# =====================================================================
# 6. LANGUAGE SUPPORT CONFIGURATION
# =====================================================================
# Language mapping for translation and TTS
LANGUAGE_MAP = {
    "en": {"name": "English", "tts_code": "en"},
    "es": {"name": "Spanish", "tts_code": "es"},
    "fr": {"name": "French", "tts_code": "fr"},
    "de": {"name": "German", "tts_code": "de"},
    "it": {"name": "Italian", "tts_code": "it"},
    "pt": {"name": "Portuguese", "tts_code": "pt"},
    "ru": {"name": "Russian", "tts_code": "ru"},
    "ja": {"name": "Japanese", "tts_code": "ja"},
    "ko": {"name": "Korean", "tts_code": "ko"},
    "zh": {"name": "Chinese (Simplified)", "tts_code": "zh"},
    "ar": {"name": "Arabic", "tts_code": "ar"},
    "hi": {"name": "Hindi", "tts_code": "hi"},
    "nl": {"name": "Dutch", "tts_code": "nl"},
    "pl": {"name": "Polish", "tts_code": "pl"},
    "tr": {"name": "Turkish", "tts_code": "tr"},
    "sv": {"name": "Swedish", "tts_code": "sv"},
    "cs": {"name": "Czech", "tts_code": "cs"},
    "th": {"name": "Thai", "tts_code": "th"},
    "vi": {"name": "Vietnamese", "tts_code": "vi"},
}

def translate_text(text, target_lang="en"):
    """Translate text to target language using Google Translator"""
    if target_lang == "en":
        return text  # No translation needed for English
    
    try:
        translator = GoogleTranslator(source="en", target=target_lang)
        translated = translator.translate(text)
        return translated
    except Exception as e:
        print(f"Translation error: {e}")
        return text  # Return original text if translation fails

# =====================================================================
# 7. CAPTION GENERATION (EXACT GRADIO)
# =====================================================================
def evaluate(image_path):
    features = extract_features(image_path)
    features = encoder(features)

    hidden = decoder.init_state(batch_size=1)
    dec_input = tf.expand_dims([tokenizer.word_index["<start>"]], 0)

    result = []

    for _ in range(max_length):
        predictions, hidden, _ = decoder(dec_input, features, hidden)
        predicted_id = tf.argmax(predictions[0]).numpy()

        word = tokenizer.index_word.get(predicted_id, "")
        if word == "<end>" or word == "":
            break

        result.append(word)
        dec_input = tf.expand_dims([predicted_id], 0)

    return " ".join(result)

# =====================================================================
# 8. API ROUTES (JSON RESPONSES FOR REACT FRONTEND)
# =====================================================================

@app.route("/api/health", methods=["GET"])
def health():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "message": "Image Captioning API is running"
    }), 200

@app.route("/api/languages", methods=["GET"])
def get_languages():
    """Get list of supported languages"""
    languages = []
    for code, info in LANGUAGE_MAP.items():
        languages.append({
            "code": code,
            "name": info["name"],
            "tts_code": info["tts_code"]
        })
    return jsonify({
        "languages": languages
    }), 200


# =====================================================================
# AUTH HELPERS & ROUTES (SQLite)
# =====================================================================
def get_auth_token():
    """Extract Bearer token from Authorization header."""
    auth = request.headers.get("Authorization")
    if auth and auth.startswith("Bearer "):
        return auth[7:].strip()
    return None


@app.route("/api/auth/signup", methods=["POST"])
def signup():
    """Register a new user. Expects JSON: { \"email\", \"password\" }."""
    try:
        data = request.get_json(force=True, silent=True) or {}
        email = (data.get("email") or "").strip()
        password = data.get("password") or ""
        if not email or not password:
            return jsonify({
                "success": False,
                "error": "Email and password are required"
            }), 400
        if len(password) < 6:
            return jsonify({
                "success": False,
                "error": "Password must be at least 6 characters"
            }), 400
        user = db.create_user(email, password)
        if not user:
            return jsonify({
                "success": False,
                "error": "An account with this email already exists"
            }), 409
        token = db.create_session(user["id"])
        return jsonify({
            "success": True,
            "token": token,
            "user": {"id": user["id"], "email": user["email"], "created_at": user["created_at"]}
        }), 201
    except Exception as e:
        print(f"Signup error: {e}")
        return jsonify({"success": False, "error": "Internal server error"}), 500


@app.route("/api/auth/login", methods=["POST"])
def login():
    """Login. Expects JSON: { \"email\", \"password\" }. Returns token and user."""
    try:
        data = request.get_json(force=True, silent=True) or {}
        email = (data.get("email") or "").strip()
        password = data.get("password") or ""
        if not email or not password:
            return jsonify({
                "success": False,
                "error": "Email and password are required"
            }), 400
        user = db.verify_user(email, password)
        if not user:
            return jsonify({
                "success": False,
                "error": "Invalid email or password"
            }), 401
        token = db.create_session(user["id"])
        return jsonify({
            "success": True,
            "token": token,
            "user": {"id": user["id"], "email": user["email"], "created_at": user["created_at"]}
        }), 200
    except Exception as e:
        print(f"Login error: {e}")
        return jsonify({"success": False, "error": "Internal server error"}), 500


@app.route("/api/auth/me", methods=["GET"])
def auth_me():
    """Return current user if Authorization: Bearer <token> is valid."""
    token = get_auth_token()
    if not token:
        return jsonify({"success": False, "error": "Not authenticated"}), 401
    user = db.get_user_by_token(token)
    if not user:
        return jsonify({"success": False, "error": "Invalid or expired token"}), 401
    return jsonify({
        "success": True,
        "user": {"id": user["id"], "email": user["email"], "created_at": user["created_at"]}
    }), 200


@app.route("/api/auth/logout", methods=["POST"])
def logout():
    """Invalidate the current session (Bearer token)."""
    token = get_auth_token()
    if token:
        db.delete_session(token)
    return jsonify({"success": True}), 200


@app.route("/api/predict", methods=["POST"])
def predict():
    """Generate caption for uploaded image"""
    try:
        # Check if image file is present
        if "image" not in request.files:
            return jsonify({
                "success": False,
                "error": "No image file provided"
            }), 400

        file = request.files["image"]
        
        # Check if file is selected
        if file.filename == "":
            return jsonify({
                "success": False,
                "error": "No file selected"
            }), 400

        # Check if file type is allowed
        if not allowed_file(file.filename):
            return jsonify({
                "success": False,
                "error": f"File type not allowed. Allowed types: {', '.join(ALLOWED_EXTENSIONS)}"
            }), 400

        # Generate unique filename to avoid conflicts
        file_extension = file.filename.rsplit('.', 1)[1].lower()
        unique_filename = f"{uuid.uuid4()}.{file_extension}"
        img_path = os.path.join(UPLOAD_FOLDER, unique_filename)
        file.save(img_path)

        # Get selected language (default to English)
        selected_lang = request.form.get("language", "en")
        if selected_lang not in LANGUAGE_MAP:
            selected_lang = "en"

        
        try:
            
            caption_en = predicts.caption_image(img_path)

        except Exception as e:
            print(f"Error occurred while predicting caption: {e}")
            caption_en = None
        if not caption_en or not caption_en.strip():
            caption_en = evaluate(img_path)
        
        # Translate caption if language is not English
        if selected_lang == "en":
            caption = caption_en
        else:
            caption = translate_text(caption_en, selected_lang)

        # Generate audio in selected language
        audio_filename = f"{uuid.uuid4()}.mp3"
        audio_path = os.path.join(UPLOAD_FOLDER, audio_filename)
        tts_lang_code = LANGUAGE_MAP[selected_lang]["tts_code"]
        audio_generated = False
        
        try:
            tts = gTTS(text=caption, lang=tts_lang_code, slow=False)
            tts.save(audio_path)
            audio_generated = True
        except Exception as e:
            print(f"TTS error for language {tts_lang_code}: {e}")
            # Fallback to English if TTS fails
            try:
                tts = gTTS(text=caption_en, lang="en", slow=False)
                tts.save(audio_path)
                audio_generated = True
            except Exception as e2:
                print(f"TTS fallback error: {e2}")
                audio_generated = False

        # Return JSON response
        response = {
            "success": True,
            "caption": caption,
            "caption_en": caption_en,
            "language": selected_lang,
            "language_name": LANGUAGE_MAP[selected_lang]["name"],
            "image_url": f"/api/static/{unique_filename}",
            "audio_url": f"/api/static/{audio_filename}" if audio_generated else None
        }

        return jsonify(response), 200

    except Exception as e:
        print(f"Error in predict endpoint: {e}")
        return jsonify({
            "success": False,
            "error": f"Internal server error: {str(e)}"
        }), 500

@app.route("/api/static/<filename>", methods=["GET"])
def serve_static(filename):
    """Serve static files (images and audio)"""
    try:
        # Security: prevent directory traversal
        filename = os.path.basename(filename)
        file_path = os.path.join(UPLOAD_FOLDER, filename)
        
        if os.path.exists(file_path) and os.path.isfile(file_path):
            # Determine MIME type based on file extension
            if filename.lower().endswith(('.mp3', '.mpeg', '.mpga')):
                mimetype = 'audio/mpeg'
            elif filename.lower().endswith(('.wav', '.wave')):
                mimetype = 'audio/wav'
            elif filename.lower().endswith(('.ogg', '.oga')):
                mimetype = 'audio/ogg'
            elif filename.lower().endswith(('.jpg', '.jpeg')):
                mimetype = 'image/jpeg'
            elif filename.lower().endswith('.png'):
                mimetype = 'image/png'
            elif filename.lower().endswith('.gif'):
                mimetype = 'image/gif'
            elif filename.lower().endswith('.webp'):
                mimetype = 'image/webp'
            else:
                mimetype = None
            
            response = send_file(file_path, mimetype=mimetype)
            # Add headers for audio streaming
            if mimetype and mimetype.startswith('audio/'):
                response.headers['Accept-Ranges'] = 'bytes'
                response.headers['Cache-Control'] = 'public, max-age=3600'
            return response
        else:
            return jsonify({
                "success": False,
                "error": "File not found"
            }), 404
    except Exception as e:
        print(f"Error serving static file: {e}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

# =====================================================================
# 9. LEGACY ROUTES (OPTIONAL - FOR BACKWARD COMPATIBILITY)
# =====================================================================
@app.route("/")
def index():
    return jsonify({
        "message": "Image Captioning API",
        "version": "1.0",
        "endpoints": {
            "health": "/api/health",
            "languages": "/api/languages",
            "predict": "/api/predict (POST)",
            "static": "/api/static/<filename>",
            "auth_signup": "/api/auth/signup (POST)",
            "auth_login": "/api/auth/login (POST)",
            "auth_me": "/api/auth/me (GET)",
            "auth_logout": "/api/auth/logout (POST)"
        }
    }), 200

@app.route("/upload")
def upload():
    return jsonify({
        "message": "Use /api/predict endpoint to upload images"
    }), 200

@app.route("/stories")
def stories():
    return jsonify({
        "message": "Stories endpoint not implemented"
    }), 200

@app.route("/developers")
def developers():
    return jsonify({
        "message": "Developers endpoint not implemented"
    }), 200

# Legacy predict route (redirects to API)
@app.route("/predict", methods=["POST"])
def predict_legacy():
    return predict()

# =====================================================================
# RUN SERVER
# =====================================================================
if __name__ == "__main__":
    app.run(debug=False)
