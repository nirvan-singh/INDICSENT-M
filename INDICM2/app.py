# =====================================================
# IndicSent-M — Professional + Lively Flask Web App 🚀
# Multimodal Sentiment Analysis for Indian Languages & Memes
# =====================================================

import io
import os
import traceback
from flask import Flask, request, jsonify, render_template, send_from_directory
from PIL import Image, ImageStat

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max upload

# Lazy-loaded model state
memsem_model = None
model_status = "uninitialized"


def try_load_memsem():
    """
    Attempt to load original TensorFlow MemSem weights if TF + weights exist.
    Otherwise gracefully fall back to Smart Demo Engine so the app always runs.
    """
    global memsem_model, model_status
    if model_status != "uninitialized":
        return memsem_model

    weights_exists = os.path.exists("model/MemSem.index") or os.path.exists("model/MemSem")
    if not weights_exists:
        model_status = "demo"
        return None

    try:
        from model import Classifier
        cls = Classifier(metrics=False, plot_model_diagram=False, summary=False)
        built = cls.build()
        built.load_weights("./model/MemSem")
        memsem_model = (cls, built)
        model_status = "memsem_tf"
        print("✅ Loaded trained MemSem (VGG19 + BERT) weights!")
        return memsem_model
    except Exception as e:
        print(f"⚠️ Could not load TF MemSem weights ({e}). Running Smart Demo Engine.")
        model_status = "demo"
        return None


def analyze_image_vibe(pil_img):
    """
    Lightweight visual mood signal (brightness + saturation + warmth)
    used in demo mode when trained TF weights aren't present.
    """
    hsv = pil_img.convert("HSV")
    stat_hsv = ImageStat.Stat(hsv)
    _, mean_sat, mean_val = stat_hsv.mean  # 0..255

    rgb = pil_img.convert("RGB")
    r, g, b = ImageStat.Stat(rgb).mean

    brightness = mean_val / 255.0
    saturation = mean_sat / 255.0
    warmth = (r - b) / 255.0  # >0 warm, <0 cool/dark

    # Bright & colorful images lean positive; very dark/desaturated lean negative
    pos_boost = max(0.0, (brightness - 0.45) * 0.25 + saturation * 0.15 + max(0.0, warmth) * 0.1)
    neg_boost = max(0.0, (0.45 - brightness) * 0.30 + max(0.0, -warmth) * 0.1)
    return pos_boost, neg_boost, round(brightness, 2), round(saturation, 2)


def smart_demo_predict(text, pil_img):
    """
    Balanced text + visual heuristic engine for live demos without saved weights.
    """
    pos_words = {
        "good", "great", "amazing", "awesome", "love", "happy", "funny", "lol",
        "haha", "wholesome", "best", "nice", "cool", "win", "success", "legend",
        "cute", "mast", "badhiya", "zabardast", "khushi", "achha", "wah", "perfect"
    }
    neg_words = {
        "bad", "terrible", "worst", "hate", "sad", "angry", "awful", "horrible",
        "pathetic", "cringe", "trash", "stupid", "fail", "pain", "cry", "depressed",
        "bakwas", "bura", "bekar", "gussa", "rona", "toxic", "dark", "offensive"
    }
    negations = {"not", "no", "never", "neither", "nahi", "mat"}

    tokens = [t.strip(".,!?\"'()[]{}:;") for t in text.lower().split()] if text else []
    pos_score, neg_score, neu_score = 0.22, 0.22, 0.56

    for i, tok in enumerate(tokens):
        flipped = i > 0 and tokens[i - 1] in negations
        if tok in pos_words:
            if flipped:
                neg_score += 0.24
            else:
                pos_score += 0.24
        elif tok in neg_words:
            if flipped:
                pos_score += 0.18
            else:
                neg_score += 0.24

    visual_meta = None
    if pil_img is not None:
        p_b, n_b, bright, sat = analyze_image_vibe(pil_img)
        pos_score += p_b
        neg_score += n_b
        visual_meta = {"brightness": bright, "saturation": sat}

    total = pos_score + neg_score + neu_score
    pos_p = pos_score / total
    neg_p = neg_score / total
    neu_p = neu_score / total

    scores = {"positive": pos_p, "neutral": neu_p, "negative": neg_p}
    sentiment = max(scores, key=scores.get)

    return {
        "sentiment": sentiment,
        "confidence": {
            "positive": round(pos_p, 4),
            "neutral": round(neu_p, 4),
            "negative": round(neg_p, 4),
        },
        "mode": "IndicSent-M (Live Demo Engine)",
        "visual_meta": visual_meta,
    }


def tf_memsem_predict(loaded, text, pil_img):
    """Run actual MemSem VGG19 + BERT inference."""
    import numpy as np
    from preprocessing import preprocess_txt

    cls_obj, keras_model = loaded
    clean_txt = preprocess_txt(text or "")
    input_id, token_type_id, attention_mask = cls_obj.encode([clean_txt])

    if pil_img is not None:
        img_resized = pil_img.convert("RGB").resize((224, 224), Image.BICUBIC)
        img_arr = np.asarray(img_resized, dtype=np.float32) // 255.0
    else:
        img_arr = np.zeros((224, 224, 3), dtype=np.float32)

    img_batch = np.expand_dims(img_arr, axis=0)
    probs = keras_model.predict([input_id, token_type_id, attention_mask, img_batch])[0]
    # Original model.py mapping: 0 = neutral, 1 = positive, 2 = negative
    neu_p, pos_p, neg_p = float(probs[0]), float(probs[1]), float(probs[2])
    scores = {"positive": pos_p, "neutral": neu_p, "negative": neg_p}
    sentiment = max(scores, key=scores.get)

    return {
        "sentiment": sentiment,
        "confidence": {
            "positive": round(pos_p, 4),
            "neutral": round(neu_p, 4),
            "negative": round(neg_p, 4),
        },
        "mode": "IndicSent-M (Trained Model)",
        "visual_meta": None,
    }


@app.route("/")
def index():
    try_load_memsem()
    return render_template("index.html", model_status=model_status)


@app.route("/dataset/<path:filename>")
def dataset_file(filename):
    """Serve sample meme / architecture image from dataset/"""
    return send_from_directory("dataset", filename)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        text = request.form.get("text", "").strip()
        image_file = request.files.get("image")
        sample_path = request.form.get("sample_image", "").strip()

        if not text and not image_file and not sample_path:
            return jsonify({"error": "Please enter a meme caption or upload an image."}), 400

        pil_img = None
        if image_file and image_file.filename:
            pil_img = Image.open(io.BytesIO(image_file.read())).convert("RGB")
        elif sample_path == "sample_meme" and os.path.exists("dataset/3_tile_MEME.jpg"):
            pil_img = Image.open("dataset/3_tile_MEME.jpg").convert("RGB")

        loaded = try_load_memsem()
        if loaded is not None:
            result = tf_memsem_predict(loaded, text, pil_img)
        else:
            result = smart_demo_predict(text, pil_img)

        return jsonify(result)

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("=" * 55)
    print("🎭 IndicSent-M — Multimodal Sentiment Analyzer")
    print("🌐 Open in browser: http://localhost:5000")
    print("=" * 55)
    app.run(debug=True, port=5000)
