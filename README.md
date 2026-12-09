# Handwritten Digit Recognition — Day 21

A small **neural network that reads handwritten digits (0–9)** from 8×8
greyscale images — the first Advanced project in the series, and the first
real computer-vision project.

It uses scikit-learn's built-in digits dataset: **1,797 real handwritten
digit images** (the classic UCI ML hand-written digits set). No download,
no API key, runs offline, trains in about 2 seconds on CPU.

## How to run

```bash
pip install -r requirements.txt

# Train, evaluate on 360 held-out images, show sample predictions
python digit_recognizer.py

# Show one held-out test image as ASCII art
python digit_recognizer.py --sample 7

# Predict a digit you draw in ASCII art (8 rows, separated by '/')
# '.' empty, '+' half ink, '#' full ink
python digit_recognizer.py --ascii "....####/.......#/.......#/....####/.......#/.......#/....####/........"

# Predict from 64 comma-separated pixel values (0-16)
python digit_recognizer.py --predict 0,0,5,13,9,1,0,0,...

# Interactive mode — draw a digit by typing 8 rows of 8 characters
python digit_recognizer.py --interactive
```

Example:

```
$ python digit_recognizer.py
Training on 1437 images, testing on 360...
Test accuracy: 98.06% (360 held-out images)

Sample predictions (true -> predicted):

Test image #0: true=5, predicted=5
  +#@#.
  #. .
  @...
 .@@#@.
  .  ++
 .   #.
 +@..@.
  +@@.
```

## Run the tests

```bash
python -m unittest discover -v
```

## How it works

1. **Dataset** — `sklearn.datasets.load_digits`: 1,797 handwritten 8×8
   images, pixel values 0–16, labels 0–9. Built into scikit-learn, so the
   project runs fully offline.
2. **Split** — stratified 80/20 split: 1,437 images train, 360 held out
   for an honest accuracy number. Pixel values are scaled 0–16 → 0–1.
3. **Model** — a small feed-forward neural network
   (`MLPClassifier`, 64 inputs → 64 hidden units → 10 outputs),
   trained with `random_state=42` so results are reproducible.
4. **Evaluation** — accuracy plus a 10×10 confusion matrix on the held-out
   images. Test accuracy is **98.06%**.
5. **Prediction** — `predict_pixels` takes 64 pixel values; `parse_ascii`
   turns a hand-drawn 8×8 text picture into pixels, so you can draw a
   digit in the terminal and watch it get recognised.

## What you learn

- Loading a classic image dataset and splitting it honestly (train/test)
- How a neural network classifies images: pixels in, digit out
- Accuracy and confusion matrices — what "98% accurate" actually means
- Turning a model into a usable tool: ASCII-art input, CLI, interactive mode

## Note on CNNs

The roadmap lists this day as "CNN, image data". This project uses a
feed-forward neural network (MLP) on the 8×8 images — the right first step
for a CPU-only, zero-cost project. A convolutional layer is the natural
next step, and Day 23 (Object Detection) builds on this image pipeline.
