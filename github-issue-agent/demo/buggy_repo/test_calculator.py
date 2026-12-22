import unittest

from calculator import average, maximum, total


class TestCalculator(unittest.TestCase):
    def test_average(self):
        self.assertEqual(average([10, 20, 30]), 20.0)

    def test_average_single(self):
        self.assertEqual(average([5]), 5.0)

    def test_average_empty(self):
        self.assertEqual(average([]), 0.0)

    def test_total(self):
        self.assertEqual(total([1, 2, 3]), 6)

    def test_maximum(self):
        self.assertEqual(maximum([3, 9, 4]), 9)


if __name__ == "__main__":
    unittest.main()
