from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
import wfdb
from torch import nn

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "noise-holter-database-1.0.0" / "wfdb_files"
MODEL = ROOT / "model.pt"
LABELS = ("Clean", "N1", "N2")
WINDOW = 1000


def records(*, train):
    headers = {p.stem: p for p in DATA.glob("*.hea")}
    paths = []
    missing = 0
    for line in (DATA.parent / "RECORDS").read_text().splitlines():
        name = line.rsplit("/", 1)[-1]
        path = headers.pop(name, None)
        if (int(name.split("-")[0]) <= 197) != train:
            continue
        if path is None:
            missing += 1
        else:
            paths.append(path)
    if headers or (train and missing):
        raise ValueError("Check the record list against the dataset files")
    if missing:
        print(f"Missing {missing} test records. Evaluating {len(paths)} available records.")
    return paths


def read_record(path, *, train=False):
    options = {} if train else {"channels": [0], "stop": WINDOW}
    record = wfdb.read_record(path, layout="uniform", **options)
    signal = record.signals.values
    if record.metadata.fs != 200 or not np.isfinite(signal).all():
        raise ValueError(f"{path} requires a finite 200 Hz ECG")
    if not train and len(signal) < WINDOW:
        raise ValueError(f"{path} requires at least five seconds")
    return signal, record.metadata.comments


def label(comments):
    name = " ".join(comments or ()).partition("CLASS:")[2].split("|")[0].strip()
    return LABELS.index(name)


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(width, width, 7, padding=3, bias=False),
            nn.BatchNorm1d(width), nn.ReLU(), nn.Dropout(.15),
            nn.Conv1d(width, width, 5, padding=2, bias=False),
            nn.BatchNorm1d(width))

    def forward(self, x):
        return torch.relu(x + self.net(x))


def network():
    layers = []
    for inp, out, kernel, stride in [(2, 16, 15, 4), (16, 32, 7, 2), (32, 64, 5, 2)]:
        layers.extend([nn.Conv1d(inp, out, kernel, stride, kernel // 2, bias=False),
                       nn.BatchNorm1d(out), nn.ReLU()])
        if inp == 2:
            layers.append(nn.MaxPool1d(2))
        layers.append(Residual(out))
    return nn.Sequential(*layers, nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(64, 3))


def channels(x):
    x = x - x.mean(1, keepdim=True)
    slope = x.diff(dim=1, prepend=x[:, :1])
    return torch.stack([x, 5 * slope], dim=1)


def load_model():
    torch.set_num_threads(1)
    net = network()
    net.load_state_dict(torch.load(MODEL, map_location="cpu", weights_only=True))
    return net.eval()


@torch.inference_mode()
def predict(model, signals):
    x = channels(torch.as_tensor(signals, dtype=torch.float32))
    scores = (model(x) + model(-x)) / 2
    # Selected on grouped training folds to reduce missed N2 cases.
    decision = scores.softmax(1)
    decision[:, 2] *= 1.5
    return decision.argmax(1).numpy()


def classify(path):
    signal, _ = read_record(path)
    return LABELS[predict(load_model(), signal.T)[0]]


if __name__ == "__main__":
    parser = ArgumentParser(description="Classify five seconds of a WFDB recording.")
    parser.add_argument("record", type=Path)
    print(classify(parser.parse_args().record))