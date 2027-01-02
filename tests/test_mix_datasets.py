import unittest

from training.transformer.mix_datasets import (
    _calc_number_of_files_to_take,
    mix_training_sets,
)


class TestMixDataSets(unittest.TestCase):

    def test_mix_training_sets(self) -> None:
        dataset1 = ["a", "b", "c", "d", "e", "f", "g"]
        dataset2 = ["1", "2", "3", "5", "6"]
        dataset3 = ["x", "y", "z"]
        actual = mix_training_sets([dataset1, dataset2, dataset3], [0.5, 1.0, 1.0], 10)
        self.assertEqual(len(actual), 10)
        for element in dataset2:
            self.assertTrue(element in actual)
        for element in dataset3:
            self.assertTrue(element in actual)

    def test_source_without_a_share(self) -> None:
        actual = mix_training_sets([["a"], ["b"], ["c"]], [1.0, 1.0, 1.0], 1)
        self.assertEqual(len(actual), 1)

    def test_more_files_than_available_takes_all(self) -> None:
        actual = mix_training_sets([["a", "b"], [], ["c"]], [1.0, 1.0, 0.5], 10)
        self.assertEqual(sorted(actual), ["a", "b", "c"])

    def test_source_without_weight_is_not_used(self) -> None:
        actual = mix_training_sets([["a", "b"], ["c"]], [1.0, 0.0], 3)
        self.assertEqual(sorted(actual), ["a", "b"])

    def test_every_amount_is_met(self) -> None:
        for amount in range(20):
            sources = [
                {"len": n, "weight": w, "id": i}
                for i, (n, w) in enumerate([(7, 0.5), (5, 1.0), (3, 0.1)])
            ]
            taken = _calc_number_of_files_to_take(sources, amount)
            self.assertEqual(sum(taken), min(amount, 15))
            self.assertTrue(all(t <= s["len"] for t, s in zip(taken, sources, strict=True)))
