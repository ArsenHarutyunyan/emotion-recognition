# Emotion Recognition

Recognize facial emotions from **photos** and **live webcam video**, right in the
browser. The project has two parts:

- **Web app** (`index.html` + `emotion_real.onnx`) — detects a face in any image
  or live camera frame and predicts the emotion. Runs fully in the browser.
- **Your own model** (`train.py`) — trains a CNN from scratch on the FER2013
  dataset and exports `model.onnx`. This is the "built from scratch" part.

## Features
- 🎥 **Live camera** — emotions in real time, with a box drawn around the face.
- 🖼️ **Photo upload** — drag & drop or pick any image.
- 🧠 Automatic face detection (MediaPipe), so background doesn't matter.
- 8 emotions: Anger, Contempt, Disgust, Fear, Happiness, Neutral, Sadness, Surprise.
- 100% client-side — images/video never leave the browser.

## Project structure
```
index.html          web app (camera + photo)
emotion_real.onnx   ready model trained on AffectNet (used by the web app)
train.py            train your own model on FER2013
emotion_real.py     command-line emotion recognition (HSEmotion)
README.md           this file
requirements.txt    python dependencies for training
```

## Run the web app (locally)
The web app needs to be served over HTTP (and HTTPS for the camera):
```
python -m http.server 8000
```
Open http://localhost:8000, wait for "Ready", then:
- **Start camera** for live recognition, or
- **Upload photo** / drag an image in.

> An internet connection is required: the inference engine (onnxruntime-web) and
> the face detector are loaded from a CDN at runtime.
> The camera works only over **https** or on **localhost** (browser rule).

## Deploy (public link)
The app is just static files (`index.html` + `emotion_real.onnx`). Host them on
any static host:
- **Cloudflare Pages** — Workers & Pages → Create application → Pages →
  Use direct upload → drop the files/zip → Deploy. Get a `*.pages.dev` link.
- **GitHub Pages** or **Netlify** also work the same way.

Camera and photo recognition both work on the deployed (https) site.

## Train your own model (FER2013)
Data layout:
```
data/
  train/<class>/*.png
  test/<class>/*.png
```
Install (for an RTX 50-series GPU use CUDA 12.8):
```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install numpy onnx
```
Train:
```
python train.py --data ./data --epochs 60 --batch 128
```
Outputs `best.pth` and `model.onnx`.

### Honest note on accuracy
FER2013 is a hard, noisy dataset. A realistic target is **65–70%**; the world
record is **~73–76%**, and human accuracy is **~65%**. A FER2013 model does **not**
generalize well to real color selfies — that is why the web app uses an AffectNet
model instead.

## How it works
Two neural networks run in sequence:
1. **Face detector** (MediaPipe) finds *where* the face is — it returns a box, not
   an identity. Nothing is saved or uploaded.
2. **Emotion model** takes the cropped face (resized to 224×224) and predicts the
   emotion probabilities.
