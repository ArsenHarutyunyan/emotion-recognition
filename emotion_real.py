"""
Emotion recognition on REAL photos (selfies) using HSEmotion.
The model is trained on AffectNet — in-the-wild faces (color, varied lighting),
so unlike a FER2013 model it works well on ordinary phone photos.

Install (once):
    pip install hsemotion timm opencv-python

Run (single photo):
    python emotion_real.py path/to/selfie.jpg

Run (all photos in a folder):
    python emotion_real.py path/to/folder

8 emotions: Anger, Contempt, Disgust, Fear, Happiness, Neutral, Sadness, Surprise.
"""
import sys, os, glob, functools
import cv2
import torch
# Newer PyTorch defaults to weights_only=True, which can't load HSEmotion's
# pickled model. Force the legacy behavior before importing the library.
torch.load = functools.partial(torch.load, weights_only=False)
from hsemotion.facial_emotions import HSEmotionRecognizer

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device:', device)
fer = HSEmotionRecognizer(model_name='enet_b0_8_best_afew', device=device)

# Face detector (ships with OpenCV, nothing to download).
cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')


def analyze(path):
    img = cv2.imread(path)
    if img is None:
        print(f'{os.path.basename(path)}: could not open file')
        return
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))

    if len(faces) == 0:
        face = rgb                      # no face found -> try the whole image
        note = ' (no face found, used whole photo)'
    else:
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])  # largest face
        m = int(0.2 * w)                                    # small margin around the face
        y0, y1 = max(0, y - m), min(rgb.shape[0], y + h + m)
        x0, x1 = max(0, x - m), min(rgb.shape[1], x + w + m)
        face = rgb[y0:y1, x0:x1]
        note = ''

    emotion, scores = fer.predict_emotions(face, logits=False)
    print(f'{os.path.basename(path)}: {emotion}{note}')


def main():
    if len(sys.argv) < 2:
        print('Usage: python emotion_real.py <photo or folder>')
        return
    target = sys.argv[1]
    if os.path.isdir(target):
        files = []
        for ext in ('*.jpg', '*.jpeg', '*.png', '*.webp'):
            files += glob.glob(os.path.join(target, ext))
            files += glob.glob(os.path.join(target, ext.upper()))
        if not files:
            print('No images in the folder.')
        for f in sorted(files):
            analyze(f)
    else:
        analyze(target)


if __name__ == '__main__':
    main()
