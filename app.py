
import os

# ==========================================
# 1. ENVIRONMENT SETUP
# ==========================================

# Force TensorFlow to use CPU
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

# TensorFlow configuration
os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

# Limit TensorFlow thread usage
os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
os.environ["TF_NUM_INTEROP_THREADS"] = "1"

import joblib
import tensorflow as tf

from flask import Flask, request, jsonify, render_template
from transformers import (
    AutoTokenizer,
    TFAutoModelForSequenceClassification
)

from threading import Lock


# Disable GPU explicitly
try:
    tf.config.set_visible_devices([], "GPU")
except RuntimeError:
    pass


# ==========================================
# 2. FLASK APPLICATION
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates")
)


# ==========================================
# 3. MODEL CONFIGURATION
# ==========================================

REPO_ID = "sayan2008/customer-ticket-bert"

ENCODER_PATH = os.path.join(
    BASE_DIR,
    "label_encoder.pkl"
)

# Model components will load only when required
tokenizer = None
model = None
label_encoder = None

model_lock = Lock()


# ==========================================
# 4. LOAD MODEL COMPONENTS
# ==========================================

def load_model():

    global tokenizer, model, label_encoder

    # Return if already loaded
    if (
        tokenizer is not None
        and model is not None
        and label_encoder is not None
    ):
        return

    with model_lock:

        # Check again after acquiring lock
        if (
            tokenizer is not None
            and model is not None
            and label_encoder is not None
        ):
            return

        print("Loading BERT Tokenizer...")

        new_tokenizer = AutoTokenizer.from_pretrained(
            REPO_ID
        )

        print("Loading BERT Model...")

        with tf.device("/CPU:0"):

            new_model = TFAutoModelForSequenceClassification.from_pretrained(
                REPO_ID
            )

        print("Loading Label Encoder...")

        new_label_encoder = joblib.load(
            ENCODER_PATH
        )

        # Assign after successful loading
        tokenizer = new_tokenizer
        model = new_model
        label_encoder = new_label_encoder

        print("All Model Components Loaded Successfully!")


# ==========================================
# 5. TEXT PREPROCESSING
# ==========================================

def preprocess_text(subject, body):

    subject = subject.strip()
    body = body.strip()

    text = subject + " " + body

    return text.strip()


# ==========================================
# 6. HOME PAGE
# ==========================================

@app.route("/", methods=["GET"])
def home():

    return render_template("index.html")


# ==========================================
# 7. HEALTH CHECK API
# ==========================================

@app.route("/health", methods=["GET"])
def health():

    return jsonify({

        "status": "healthy",

        "model_loaded": model is not None,

        "tokenizer_loaded": tokenizer is not None,

        "label_encoder_loaded": label_encoder is not None

    }), 200


# ==========================================
# 8. TICKET PREDICTION API
# ==========================================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        # Receive JSON request
        data = request.get_json(silent=True)

        if not isinstance(data, dict):

            return jsonify({
                "success": False,
                "error": "Invalid JSON input"
            }), 400

        # Extract ticket details
        subject = data.get("subject", "")
        body = data.get("body", "")

        # Validate input types
        if not isinstance(subject, str) or not isinstance(body, str):

            return jsonify({
                "success": False,
                "error": "Subject and body must be text"
            }), 400

        # Validate empty input
        if not subject.strip() and not body.strip():

            return jsonify({
                "success": False,
                "error": "Ticket details cannot be empty"
            }), 400

        # Load model when prediction is requested
        load_model()

        # Preprocess text
        text = preprocess_text(subject, body)

        # Tokenize input
        inputs = tokenizer(
            text,
            max_length=128,
            padding="max_length",
            truncation=True,
            return_tensors="tf"
        )

        # Model prediction on CPU
        with tf.device("/CPU:0"):

            outputs = model(
                **inputs,
                training=False
            )

            logits = outputs.logits

            # Convert logits into probabilities
            probabilities = tf.nn.softmax(
                logits,
                axis=-1
            )

            # Get predicted class index
            predicted_id = int(
                tf.argmax(
                    probabilities,
                    axis=-1
                )[0].numpy()
            )

            # Get confidence score
            confidence = float(
                probabilities[0, predicted_id].numpy()
            )

        # Convert predicted ID into queue label
        predicted_queue = label_encoder.inverse_transform(
            [predicted_id]
        )[0]

        # Return prediction result
        return jsonify({

            "success": True,

            "predicted_queue": str(predicted_queue),

            "confidence": round(confidence, 4),

            "confidence_percentage": round(
                confidence * 100, 2
            )

        }), 200

    except Exception:

        app.logger.exception("Prediction failed")

        return jsonify({

            "success": False,

            "error": "An internal prediction error occurred"

        }), 500


# ==========================================
# 9. INVALID ROUTE HANDLING
# ==========================================

@app.errorhandler(404)
def page_not_found(error):

    return jsonify({

        "error": "Requested endpoint not found"

    }), 404


# ==========================================
# 10. RUN FLASK SERVER
# ==========================================

if __name__ == "__main__":

    port = int(os.environ.get("PORT", 5000))

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
    )
