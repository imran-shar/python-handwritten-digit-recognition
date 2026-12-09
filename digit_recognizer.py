# Handwritten Digit Recognition — Day 21
#
# Recognise a handwritten digit (0-9) from an 8x8 greyscale image using a
# small feed-forward neural network (scikit-learn MLPClassifier).
#
# Dataset: scikit-learn's built-in `load_digits` — 1,797 real 8x8 images of
# handwritten digits (the classic UCI ML hand-written digits set). No
# download, no API key, runs offline. Training takes ~2 seconds on CPU.
#
# Usage:
#   python digit_recognizer.py                 # train + evaluate + demo
#   python digit_recognizer.py --demo          # same, explicit
#   python digit_recognizer.py --sample 7      # show test image #7 as ASCII
#   python digit_recognizer.py --ascii "....####/.......#/.......#/....####/.......#/.......#/....####/........"
#                                              # predict a digit drawn in ASCII art
#   python digit_recognizer.py --interactive   # draw a digit, 8 rows of 8 chars
#   python digit_recognizer.py --predict 0,0,5,13,9,1,0,0,...
#                                              # predict from 64 pixel values (0-16)
"""Handwritten digit recognition with a small neural network."""

import argparse
import sys

import numpy as np
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

IMAGE_SIZE = 8
N_PIXELS = IMAGE_SIZE * IMAGE_SIZE
MAX_PIXEL = 16.0
TEST_SIZE = 0.2
RANDOM_STATE = 42

# ASCII art legend for drawing a digit:
#   '.' or ' '  -> empty pixel (0)
#   '+'         -> half ink (8)
#   '#'         -> full ink (16)
#   '@'         -> full ink (16)
#   '0'-'9'     -> that raw pixel value (0-9)
ASCII_VALUES = {".": 0, " ": 0, "+": 8, "#": 16, "@": 16, "x": 8, "o": 8}


def load_data():
    """Load the 1,797 handwritten 8x8 digit images. Returns (images, labels)."""
    digits = load_digits()
    return digits.images, digits.target


def split_data(images, labels, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    """Flatten images to 64 features, scale 0-16 -> 0-1, stratified split."""
    X = images.reshape(len(images), -1) / MAX_PIXEL
    return train_test_split(
        X, labels, test_size=test_size, random_state=random_state, stratify=labels
    )


def train_model(X_train, y_train):
    """Train a small neural network: 64 inputs -> 64 hidden units -> 10 outputs."""
    model = MLPClassifier(
        hidden_layer_sizes=(64,), max_iter=500, random_state=RANDOM_STATE
    )
    model.fit(X_train, y_train)
    return model


def evaluate(model, X_test, y_test):
    """Return accuracy and the 10x10 confusion matrix on held-out images."""
    predictions = model.predict(X_test)
    return {
        "accuracy": accuracy_score(y_test, predictions),
        "confusion_matrix": confusion_matrix(y_test, predictions),
        "predictions": predictions,
    }


def predict_pixels(model, pixels):
    """Predict the digit for one image given 64 pixel values (0-16).

    Raises ValueError for the wrong number of pixels or out-of-range values.
    """
    pixels = np.asarray(pixels, dtype=float)
    if pixels.size != N_PIXELS:
        raise ValueError(
            f"Expected {N_PIXELS} pixel values, got {pixels.size}."
        )
    if pixels.min() < 0 or pixels.max() > MAX_PIXEL:
        raise ValueError(
            f"Pixel values must be between 0 and {int(MAX_PIXEL)}."
        )
    return int(model.predict((pixels / MAX_PIXEL).reshape(1, -1))[0])


def parse_ascii(rows):
    """Parse 8 rows of 8 characters into 64 pixel values (0-16).

    Raises ValueError for the wrong shape or an unknown character.
    """
    if len(rows) != IMAGE_SIZE:
        raise ValueError(
            f"Expected {IMAGE_SIZE} rows, got {len(rows)}."
        )
    pixels = []
    for row in rows:
        if len(row) != IMAGE_SIZE:
            raise ValueError(
                f"Each row must have {IMAGE_SIZE} characters, got {len(row)}: {row!r}"
            )
        for ch in row:
            if ch in ASCII_VALUES:
                pixels.append(ASCII_VALUES[ch])
            elif ch.isdigit():
                pixels.append(int(ch))
            else:
                raise ValueError(
                    f"Unknown character {ch!r} — use '.', '+', '#', '@' or a digit."
                )
    return np.array(pixels, dtype=float)


def render_ascii(image):
    """Render an 8x8 image (values 0-16) as 8 rows of ASCII art.

    Only characters that parse_ascii() understands are used, so a
    rendered image can be fed back in as a drawing.
    """
    def shade(v):
        if v == 0:
            return " "
        if v <= 5:
            return "."
        if v <= 10:
            return "+"
        if v <= 13:
            return "#"
        return "@"

    rows = []
    for row in image.reshape(IMAGE_SIZE, IMAGE_SIZE):
        rows.append("".join(shade(v) for v in row))
    return "\n".join(rows)


def predict_ascii(model, rows):
    """Predict the digit for a digit drawn as 8 rows of ASCII art."""
    return predict_pixels(model, parse_ascii(rows))


def demo(model, X_test, y_test, n_samples=5):
    """Print accuracy, then show a few held-out digits as ASCII art."""
    results = evaluate(model, X_test, y_test)
    lines = [
        f"Test accuracy: {results['accuracy'] * 100:.2f}% "
        f"({len(y_test)} held-out images)",
        "",
        "Sample predictions (true -> predicted):",
    ]
    for i in range(min(n_samples, len(y_test))):
        image = X_test[i] * MAX_PIXEL
        lines.append(
            f"\nTest image #{i}: true={y_test[i]}, predicted={results['predictions'][i]}"
        )
        lines.append(render_ascii(image))
    return "\n".join(lines)


def interactive(model):
    """Let the user draw a digit with 8 rows of 8 characters."""
    print("Draw a digit: type 8 rows of 8 characters.")
    print("  '.' empty, '+' half ink, '#' full ink  (e.g. a '1' looks like)")
    print("  ....#...")
    print("  ....#...")
    print("  ....#...")
    print("  ....#...")
    print("  ....#...")
    print("  ....#...")
    print("  ....#...")
    print("  ....#...")
    rows = []
    for i in range(IMAGE_SIZE):
        row = input(f"Row {i + 1}/8: ").strip()
        rows.append(row)
    try:
        digit = predict_ascii(model, rows)
    except ValueError as exc:
        print(f"Could not read that drawing: {exc}")
        return
    print(f"\nI think that is a: {digit}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Recognise handwritten digits (0-9) with a neural network."
    )
    parser.add_argument("--demo", action="store_true", help="Train, evaluate, show samples.")
    parser.add_argument("--sample", type=int, default=None, help="Show test image N as ASCII art.")
    parser.add_argument(
        "--ascii", default=None,
        help="Predict a digit drawn in ASCII art: 8 rows separated by '/'.",
    )
    parser.add_argument(
        "--predict", default=None,
        help="Predict from 64 comma-separated pixel values (0-16).",
    )
    parser.add_argument("--interactive", action="store_true", help="Draw a digit by typing 8 rows.")
    args = parser.parse_args(argv)

    images, labels = load_data()
    X_train, X_test, y_train, y_test = split_data(images, labels)
    print(f"Training on {len(y_train)} images, testing on {len(y_test)}...")
    model = train_model(X_train, y_train)

    if args.predict is not None:
        try:
            pixels = [float(v) for v in args.predict.split(",")]
            print(f"Predicted digit: {predict_pixels(model, pixels)}")
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        return 0

    if args.ascii is not None:
        try:
            rows = args.ascii.split("/")
            print(f"Predicted digit: {predict_ascii(model, rows)}")
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        return 0

    if args.interactive:
        interactive(model)
        return 0

    if args.sample is not None:
        if not 0 <= args.sample < len(y_test):
            print(f"Error: sample must be 0-{len(y_test) - 1}.", file=sys.stderr)
            return 1
        results = evaluate(model, X_test, y_test)
        print(f"Test image #{args.sample}: true={y_test[args.sample]}, "
              f"predicted={results['predictions'][args.sample]}")
        print(render_ascii(X_test[args.sample] * MAX_PIXEL))
        return 0

    # Default (and --demo): train, evaluate, show samples.
    print(demo(model, X_test, y_test))
    return 0


if __name__ == "__main__":
    sys.exit(main())
