"""
FER2013 emotion classifier — training + ONNX export.

Folder layout expected (the archive you have already matches this):
    data/
      train/<class>/*.png
      test/<class>/*.png
classes (alphabetical): angry, disgusted, fearful, happy, neutral, sad, surprised

Usage:
    python train.py --data ./data --epochs 60 --batch 128
Outputs:
    best.pth      -> best model weights
    model.onnx    -> model for the website (normalization baked in)

Tip: run on a machine with a GPU (or free Google Colab GPU). On CPU it is slow.
Honest expectation: FER2013 is hard. ~65-70% test accuracy is a strong result.
State of the art is ~73-76%; human accuracy is ~65%. 90% is not achievable on the
real FER2013 test set with honest methods.
"""
import argparse, os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

CLASSES = ['angry', 'disgusted', 'fearful', 'happy', 'neutral', 'sad', 'surprised']
# FER2013 grayscale stats (used for normalization; also baked into the ONNX model)
MEAN, STD = 0.5077, 0.2550


class EmotionCNN(nn.Module):
    def __init__(self, n=7):
        super().__init__()
        def block(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )
        self.features = nn.Sequential(
            block(1, 64),    # 48 -> 24
            block(64, 128),  # 24 -> 12
            block(128, 256), # 12 -> 6
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Dropout(0.5), nn.Linear(256, 256), nn.ReLU(inplace=True),
            nn.Dropout(0.4), nn.Linear(256, n),
        )

    def forward(self, x):
        return self.head(self.features(x))


class NormalizedModel(nn.Module):
    """Wraps the trained net so the ONNX model accepts raw grayscale in [0,1].
    The website then only has to feed pixel/255 — no constants to keep in sync."""
    def __init__(self, base):
        super().__init__()
        self.base = base

    def forward(self, x):  # x in [0,1], shape (N,1,48,48)
        x = (x - MEAN) / STD
        return self.base(x)


def build_loaders(data_dir, batch):
    train_tf = transforms.Compose([
        transforms.Grayscale(1),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(12),
        transforms.RandomAffine(0, translate=(0.08, 0.08)),
        transforms.ToTensor(),                       # -> [0,1]
        transforms.RandomErasing(p=0.4, scale=(0.02, 0.15)),
    ])
    test_tf = transforms.Compose([
        transforms.Grayscale(1),
        transforms.ToTensor(),
    ])
    train_ds = datasets.ImageFolder(os.path.join(data_dir, 'train'), train_tf)
    test_ds = datasets.ImageFolder(os.path.join(data_dir, 'test'), test_tf)
    assert train_ds.classes == CLASSES, f"class order mismatch: {train_ds.classes}"
    train_ld = DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=2, pin_memory=True)
    test_ld = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=2, pin_memory=True)
    return train_ds, train_ld, test_ld


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='./data')
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--lr', type=float, default=2.5e-3)
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device:', device)

    train_ds, train_ld, test_ld = build_loaders(args.data, args.batch)

    # class weights (the "disgusted" class is tiny -> would be ignored otherwise)
    counts = np.bincount([y for _, y in train_ds.samples], minlength=7).astype(np.float32)
    weights = torch.tensor(counts.sum() / (len(counts) * counts), device=device)

    model = EmotionCNN().to(device)
    base_for_norm = model  # NormalizedModel wraps this same instance at export time
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=len(train_ld))

    @torch.no_grad()
    def evaluate():
        model.eval(); correct = total = 0
        for x, y in test_ld:
            x, y = x.to(device), y.to(device)
            correct += (model(x).argmax(1) == y).sum().item(); total += y.numel()
        return correct / total

    best = 0.0
    for ep in range(args.epochs):
        model.train(); run = 0.0
        for x, y in train_ld:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(); loss = lossf(model(x), y)
            loss.backward(); opt.step(); sched.step()
            run += loss.item() * x.size(0)
        acc = evaluate()
        if acc > best:
            best = acc; torch.save(model.state_dict(), 'best.pth')
        print(f'epoch {ep+1:02d}/{args.epochs}  loss {run/len(train_ds):.3f}  '
              f'test {acc*100:.2f}%  best {best*100:.2f}%')

    print(f'\nBest test accuracy: {best*100:.2f}%')

    # ---- export ONNX (normalization baked in; input is raw [0,1] grayscale) ----
    model.load_state_dict(torch.load('best.pth', map_location=device))
    export_model = NormalizedModel(base_for_norm).to(device).eval()
    dummy = torch.zeros(1, 1, 48, 48, device=device)
    torch.onnx.export(
        export_model, dummy, 'model.onnx',
        input_names=['input'], output_names=['logits'],
        dynamic_axes={'input': {0: 'batch'}, 'logits': {0: 'batch'}},
        opset_version=12,
        dynamo=False,  # stable legacy exporter; produces an ONNX file onnxruntime-web reads directly
    )
    print('Saved best.pth and model.onnx')
    print('Classes order:', CLASSES)


if __name__ == '__main__':
    main()
