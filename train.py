import numpy as np
import torch
from torch.nn import functional as F

from predict import MODEL, WINDOW, channels, label, network, read_record, records


def training_data():
    windows, targets, weights = [], [], []
    skipped = 0
    for path in records(train=True):
        signal, comments = read_record(path, train=True)
        end = len(signal) // WINDOW * WINDOW
        if not end:
            skipped += 1
            continue
        for lead in signal.T:
            windows.append(lead[:end].reshape(-1, WINDOW).astype("float32"))
            targets.append(label(comments))
            weights.append(1 / signal.shape[1])

    # Split each segment's weight between its leads, then balance the classes.
    y = np.array(targets)
    weights = np.array(weights)
    weights /= np.bincount(y, weights=weights)[y]
    counts = np.array([len(w) for w in windows])
    print(f"{len(y)} leads, {skipped} segments shorter than five seconds")
    return (torch.from_numpy(np.concatenate(windows)), counts, torch.tensor(y, dtype=torch.long),
            torch.tensor(weights / weights.mean(), dtype=torch.float32))


def train():
    torch.set_num_threads(1)
    rng = np.random.default_rng(42)
    torch.manual_seed(42)
    windows, counts, y, weights = training_data()
    starts = counts.cumsum() - counts
    model = network()
    optimizer = torch.optim.AdamW(model.parameters(), weight_decay=.01)
    epochs, batch_size = 20, 128
    steps = (len(y) + batch_size - 1) // batch_size
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=.003, epochs=epochs,
                                                    steps_per_epoch=steps)
    for epoch in range(epochs):
        # Sample one complete window per lead so long segments don't dominate.
        rows = starts + rng.integers(counts)
        order = rng.permutation(len(y))
        for start in range(0, len(y), batch_size):
            batch = order[start:start + batch_size]
            x = windows[rows[batch]]
            sign = 2 * torch.randint(0, 2, (len(batch), 1)) - 1
            scores = model(channels(x * sign))
            loss = F.cross_entropy(scores, y[batch], reduction="none")
            optimizer.zero_grad(set_to_none=True)
            (loss * weights[batch]).mean().backward()
            optimizer.step()
            schedule.step()
        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch + 1}/{epochs}", flush=True)

    temporary = MODEL.with_suffix(".tmp")
    torch.save(model.state_dict(), temporary)
    temporary.replace(MODEL)


if __name__ == "__main__":
    train()