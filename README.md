IndicSent-M (IndicM2) — Multimodal Sentiment Analysis for Memes 🎭

Project ID (PID): 10
Course: Natural Language Processing
Team:

Nirvan Singh (S24CSEU1763)
Arjun Chauhan (S24CSEU1756)
Khyati (S24CSEU1781)
📌 Overview

IndicSent-M is a multimodal sentiment analysis web application and deep learning framework that classifies social-media posts and memes into Positive, Neutral, or Negative by combining visual and textual cues.

The project pairs a VGG19 + BERT multimodal architecture (model.py) with a Flask web interface (app.py) featuring drag-and-drop meme uploads, sample meme testing, and real-time confidence breakdowns.

📁 Project Structure
text
MemSem-master/
├── app.py                   # Flask web server & inference API (/predict)
├── model.py                 # VGG19 + BERT multimodal neural network
├── preprocessing.py         # Image resizing & NLTK text lemmatization
├── datagen.py               # Dataset preparation & OCR pipeline
├── train.py                 # Model training script
├── metrics.py               # Precision, Recall, and F1 evaluation metrics
├── redditDownloader.py      # Reddit meme scraper (PRAW)
├── requirements.txt         # Legacy training dependencies
├── dataset/
│   ├── 3_tile_MEME.jpg      # Sample meme used by the web demo
│   └── Architecture.png     # Model architecture diagram
├── templates/
│   └── index.html           # Web app UI
└── static/
    ├── css/style.css        # Dark glassmorphism & animated UI styles
    └── js/app.js            # Upload, sample loader, & live chart logic
🚀 Quick Start (Run the Web App)
1. Prerequisites

To run the web interface (app.py), only Flask and Pillow are required:

bash
pip install flask pillow
2. Start the Server
bash
python app.py
3. Open in Browser

Visit http://localhost:5000

Note: If trained TensorFlow weights (./model/MemSem) are present, app.py automatically loads the full VGG19 + BERT model. Otherwise, it runs in Live Demo Engine mode using text + visual mood heuristics so the web interface works out of the box.

🧠 Model Architecture
Branch	Details	Output
Text Encoder	Frozen bert-base-uncased (seq_len=42) → Dense(768, ReLU) → Dense(256, ReLU) → Dropout(0.4)	256-dim
Image Encoder	Frozen ImageNet VGG19 → Flatten → Dense(2742, ReLU) → Dense(256, ReLU) → Dropout(0.4)	256-dim
Fusion & Head	Concatenate (512-dim) → Dense(64, ReLU) → Dense(3, Softmax)	3 classes
Training Setup (train.py)
Dataset: 10,115 Reddit memes (r/wholesomememes, r/darkmeme, r/antimeme) with Tesseract-OCR extracted captions
Optimizer & Loss: Adam(2e-5) with categorical_crossentropy
Schedule: batch_size = 32, epochs = 64, validation_split = 0.2
🧪 Sample Prompts for Testing
Positive: When your code finally runs on the first try — pure happiness and win!
Neutral: The meeting is scheduled for 4 PM in the main conference room.
Negative: This semester exam was terrible and a comp
