import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from predict import LABELS, WINDOW, label, load_model, predict, read_record, records


def error_counts(matrix):
    """Return TP, FN, FP and TN with each class treated as positive."""
    tp = matrix.diagonal()
    fn = matrix.sum(axis=1) - tp
    fp = matrix.sum(axis=0) - tp
    return np.column_stack((tp, fn, fp, matrix.sum() - tp - fn - fp))


def report(y, predictions):
    classes = [0, 1, 2]
    matrix = confusion_matrix(y, predictions, labels=classes)
    if matrix.sum() != len(y):
        raise ValueError("Unexpected class in evaluation")
    print(classification_report(y, predictions, labels=classes, target_names=LABELS,
                                digits=4, zero_division=0))
    print("Confusion matrix (rows = actual, columns = predicted)")
    print(" " * 8, *(f"{name:>7}" for name in LABELS))
    for name, row in zip(LABELS, matrix):
        print(f"{name:<8}", *(f"{value:7}" for value in row))
    print()
    print("Positive       TP    FN    FP    TN")
    for label, row in zip(LABELS, error_counts(matrix)):
        print(f"{label:<12}", *(f"{value:5}" for value in row))
    print(f"N2 called Clean: {matrix[2, 0]} | N2 called N1: {matrix[2, 1]}")
    print(f"Any noise missed: {matrix[1:, 0].sum()} | Clean flagged as noisy: {matrix[0, 1:].sum()}")

    # Fleury et al., Table 1. Reweight only the comparison, never the counts.
    counts = matrix.sum(axis=1)
    if counts.all():
        weights = (np.array([968, 706, 176]) / counts)[y]
        accuracy = accuracy_score(y, predictions, sample_weight=weights)
        macro = f1_score(y, predictions, average="macro", sample_weight=weights)
        print(f"Study mix estimate: accuracy {accuracy:.2%}, macro F1 {macro:.2%}")


def evaluate(paths=None):
    model = load_model()
    if paths is None:
        paths = records(train=False)
    if not paths:
        raise ValueError("No test records found")
    y = np.empty(len(paths), dtype=int)
    predictions = np.empty_like(y)
    for start in range(0, len(paths), 128):
        batch = slice(start, start + 128)
        X = np.empty((len(paths[batch]), WINDOW), dtype=np.float32)
        for i, path in enumerate(paths[batch]):
            signal, comments = read_record(path)
            X[i] = signal[:, 0]
            y[start + i] = label(comments)
        predictions[batch] = predict(model, X)
    report(y, predictions)
    return y, predictions


if __name__ == "__main__":
    evaluate()