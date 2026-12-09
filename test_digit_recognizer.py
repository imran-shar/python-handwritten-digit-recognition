"""Tests for the Handwritten Digit Recognition project (Day 21)."""

import unittest

import numpy as np

from digit_recognizer import (
    IMAGE_SIZE,
    N_PIXELS,
    demo,
    evaluate,
    load_data,
    parse_ascii,
    predict_ascii,
    predict_pixels,
    render_ascii,
    split_data,
    train_model,
)


class TestDataset(unittest.TestCase):
    def test_dataset_shape_and_labels(self):
        images, labels = load_data()
        self.assertEqual(images.shape, (1797, 8, 8))
        self.assertEqual(labels.shape, (1797,))
        self.assertEqual(set(labels.tolist()), set(range(10)))

    def test_pixel_values_in_range(self):
        images, _ = load_data()
        self.assertTrue(images.min() >= 0)
        self.assertTrue(images.max() <= 16)

    def test_every_digit_present(self):
        _, labels = load_data()
        for digit in range(10):
            self.assertGreater((labels == digit).sum(), 100)


class TestSplit(unittest.TestCase):
    def test_split_sizes(self):
        images, labels = load_data()
        X_train, X_test, y_train, y_test = split_data(images, labels)
        self.assertEqual(len(X_train), 1437)
        self.assertEqual(len(X_test), 360)
        self.assertEqual(X_train.shape[1], 64)

    def test_split_is_scaled_0_to_1(self):
        images, labels = load_data()
        X_train, X_test, _, _ = split_data(images, labels)
        self.assertTrue(X_train.min() >= 0)
        self.assertTrue(X_train.max() <= 1)

    def test_split_is_deterministic(self):
        images, labels = load_data()
        first = split_data(images, labels)
        second = split_data(images, labels)
        np.testing.assert_array_equal(first[0], second[0])
        np.testing.assert_array_equal(first[3], second[3])


class TestModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        images, labels = load_data()
        cls.X_train, cls.X_test, cls.y_train, cls.y_test = split_data(images, labels)
        cls.model = train_model(cls.X_train, cls.y_train)

    def test_model_predicts_all_ten_digits(self):
        predictions = self.model.predict(self.X_test)
        self.assertEqual(set(predictions.tolist()), set(range(10)))

    def test_test_accuracy_above_95_percent(self):
        results = evaluate(self.model, self.X_test, self.y_test)
        self.assertGreaterEqual(results["accuracy"], 0.95)

    def test_train_accuracy_above_test_accuracy(self):
        train_results = evaluate(self.model, self.X_train, self.y_train)
        test_results = evaluate(self.model, self.X_test, self.y_test)
        self.assertGreaterEqual(train_results["accuracy"], test_results["accuracy"])

    def test_confusion_matrix_shape_and_total(self):
        results = evaluate(self.model, self.X_test, self.y_test)
        matrix = results["confusion_matrix"]
        self.assertEqual(matrix.shape, (10, 10))
        self.assertEqual(matrix.sum(), len(self.y_test))

    def test_confusion_matrix_diagonal_dominates(self):
        results = evaluate(self.model, self.X_test, self.y_test)
        matrix = results["confusion_matrix"]
        self.assertGreater(np.trace(matrix), matrix.sum() * 0.9)

    def test_predict_pixels_returns_valid_digit(self):
        digit = predict_pixels(self.model, self.X_test[0] * 16)
        self.assertIn(digit, range(10))

    def test_predict_pixels_matches_model(self):
        expected = int(self.model.predict(self.X_test[:1])[0])
        self.assertEqual(predict_pixels(self.model, self.X_test[0] * 16), expected)

    def test_predict_pixels_rejects_wrong_length(self):
        with self.assertRaises(ValueError):
            predict_pixels(self.model, [0] * 10)

    def test_predict_pixels_rejects_out_of_range(self):
        with self.assertRaises(ValueError):
            predict_pixels(self.model, [17] * 64)
        with self.assertRaises(ValueError):
            predict_pixels(self.model, [-1] * 64)

    def test_predict_pixels_accepts_flat_list(self):
        digit = predict_pixels(self.model, [0] * 64)
        self.assertIn(digit, range(10))


class TestAscii(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        images, labels = load_data()
        X_train, X_test, y_train, y_test = split_data(images, labels)
        cls.model = train_model(X_train, y_train)
        cls.X_test, cls.y_test = X_test, y_test

    def test_parse_ascii_all_empty(self):
        pixels = parse_ascii(["........"] * 8)
        self.assertEqual(pixels.shape, (64,))
        self.assertTrue((pixels == 0).all())

    def test_parse_ascii_full_ink(self):
        pixels = parse_ascii(["########"] * 8)
        self.assertTrue((pixels == 16).all())

    def test_parse_ascii_half_ink(self):
        pixels = parse_ascii(["++++++++"] * 8)
        self.assertTrue((pixels == 8).all())

    def test_parse_ascii_digits_as_values(self):
        pixels = parse_ascii(["01234567"] * 8)
        self.assertEqual(pixels[0], 0)
        self.assertEqual(pixels[7], 7)

    def test_parse_ascii_rejects_wrong_row_count(self):
        with self.assertRaises(ValueError):
            parse_ascii(["........"] * 7)

    def test_parse_ascii_rejects_wrong_row_length(self):
        with self.assertRaises(ValueError):
            parse_ascii(["......."] * 8)

    def test_parse_ascii_rejects_unknown_character(self):
        with self.assertRaises(ValueError):
            parse_ascii(["........"] * 7 + [".......?"])

    def test_render_ascii_shape(self):
        image = np.zeros((8, 8))
        rendered = render_ascii(image)
        self.assertEqual(len(rendered.split("\n")), 8)
        self.assertTrue(all(len(row) == 8 for row in rendered.split("\n")))

    def test_render_ascii_empty_is_blank(self):
        rendered = render_ascii(np.zeros((8, 8)))
        self.assertEqual(rendered, "\n".join(["        "] * 8))

    def test_render_then_parse_round_trip(self):
        image = self.X_test[0] * 16
        rows = render_ascii(image).split("\n")
        # Rendering is lossy (6 shades), so only check shape + range.
        pixels = parse_ascii(rows)
        self.assertEqual(pixels.shape, (64,))
        self.assertTrue((pixels >= 0).all() and (pixels <= 16).all())

    def test_predict_ascii_drawn_one(self):
        one = [
            "....#...",
            "....#...",
            "....#...",
            "....#...",
            "....#...",
            "....#...",
            "....#...",
            "....#...",
        ]
        digit = predict_ascii(self.model, one)
        self.assertIn(digit, range(10))

    def test_predict_ascii_known_test_image(self):
        # A real test image rendered as ASCII should still be recognised
        # correctly most of the time; check it at least returns a digit.
        rows = render_ascii(self.X_test[0] * 16).split("\n")
        digit = predict_ascii(self.model, rows)
        self.assertIn(digit, range(10))


class TestDemo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        images, labels = load_data()
        X_train, X_test, y_train, y_test = split_data(images, labels)
        cls.model = train_model(X_train, y_train)
        cls.X_test, cls.y_test = X_test, y_test

    def test_demo_reports_accuracy(self):
        output = demo(self.model, self.X_test, self.y_test)
        self.assertIn("Test accuracy:", output)
        self.assertIn("%", output)

    def test_demo_shows_samples(self):
        output = demo(self.model, self.X_test, self.y_test, n_samples=3)
        self.assertEqual(output.count("Test image #"), 3)
        self.assertIn("true=", output)

    def test_demo_zero_samples(self):
        output = demo(self.model, self.X_test, self.y_test, n_samples=0)
        self.assertIn("Test accuracy:", output)
        self.assertNotIn("Test image #", output)


if __name__ == "__main__":
    unittest.main()
