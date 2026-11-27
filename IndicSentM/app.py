from flask import Flask, request, jsonify, render_template, redirect, url_for, session
from functools import wraps
import os, io, torch, traceback
from PIL import Image

app = Flask(__name__)
app.secret_key = 'indicsent_secret_key_2026'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

DEFAULT_USERNAME = 'admin'
DEFAULT_PASSWORD = 'vibe2026'

model     = None
tokenizer = None
device    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if not session.get('logged_in'):
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated


@app.route('/login', methods=['GET', 'POST'])
def login():
    if session.get('logged_in'):
        return redirect(url_for('index'))
    error = None
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '').strip()
        if username == DEFAULT_USERNAME and password == DEFAULT_PASSWORD:
            session['logged_in'] = True
            session['username']  = username
            return redirect(url_for('index'))
        else:
            error = 'Wrong username or password. Try again!'
    return render_template('login.html', error=error)


@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))


@app.route('/')
@login_required
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
@login_required
def predict():
    try:
        text       = request.form.get('text', '').strip()
        image_file = request.files.get('image')
        if not text and not image_file:
            return jsonify({'error': 'Please provide text or image!'}), 400
        image = None
        if image_file:
            image = Image.open(io.BytesIO(image_file.read())).convert('RGB')
        loaded_model = load_model()
        result = demo_predict(text, image) if loaded_model is None else real_predict(loaded_model, text, image)
        return jsonify(result)
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


def load_model():
    global model
    if model is not None:
        return model
    try:
        from src.fusion_model import MultimodalSentimentModel
        path = 'models/best_model.pth'
        if not os.path.exists(path):
            return None
        model = MultimodalSentimentModel()
        model.load_state_dict(torch.load(path, map_location=device))
        model.to(device).eval()
        return model
    except:
        return None


def demo_predict(text, image):
    neg_words = ['terrible','bad','sad','worst','pathetic','horrible','hate','angry','bakwas','bura','bekar']
    pos_words = ['amazing','love','great','best','happy','awesome','excellent','mast','badhiya','wah']
    lower = text.lower() if text else ''
    pos, neg, neu = 0.2, 0.2, 0.6
    for w in pos_words:
        if w in lower: pos += 0.12
    for w in neg_words:
        if w in lower: neg += 0.12
    total = pos + neg + neu
    pos /= total; neg /= total; neu /= total
    sentiment = 'positive' if pos > neg and pos > neu else 'negative' if neg > pos and neg > neu else 'neutral'
    return {'sentiment': sentiment, 'confidence': {'positive': round(pos,3), 'neutral': round(neu,3), 'negative': round(neg,3)}, 'demo_mode': True}


def real_predict(model, text, image):
    global tokenizer
    from transformers import AutoTokenizer
    import torchvision.transforms as T
    import torch.nn.functional as F
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained('xlm-roberta-base')
    if text:
        enc  = tokenizer(text, max_length=128, padding='max_length', truncation=True, return_tensors='pt')
        ids  = enc['input_ids'].to(device)
        mask = enc['attention_mask'].to(device)
    else:
        ids  = torch.zeros(1,128,dtype=torch.long).to(device)
        mask = torch.zeros(1,128,dtype=torch.long).to(device)
    transform = T.Compose([T.Resize((224,224)), T.ToTensor(), T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
    img_t = transform(image).unsqueeze(0).to(device) if image else torch.zeros(1,3,224,224).to(device)
    with torch.no_grad():
        probs = F.softmax(model(ids, mask, img_t), dim=-1).squeeze().tolist()
    names = ['negative','neutral','positive']
    return {'sentiment': names[probs.index(max(probs))], 'confidence': {'negative': round(probs[0],3), 'neutral': round(probs[1],3), 'positive': round(probs[2],3)}, 'demo_mode': False}


if __name__ == '__main__':
    print("🚀 IndicSent-M starting...")
    print(f"🔐 Login: Username = {DEFAULT_USERNAME}  |  Password = {DEFAULT_PASSWORD}")
    print(f"🌐 Open: http://localhost:5000")
    app.run(debug=True, port=5000)
