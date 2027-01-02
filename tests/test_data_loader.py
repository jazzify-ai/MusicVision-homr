import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from homr.transformer.configs import Config
from training.transformer import data_loader
from training.transformer.data_loader import (
    DataLoader,
    load_dataset,
    source_id,
    split_by_source,
)


def _samples() -> list[str]:
    result = []
    for score in range(40):
        for staff in range(1, 1 + score % 7):
            result.append(f"datasets/Lieder/flat/op-{score}-1-{staff}.png,{score}-{staff}.tokens\n")
    return result


class TestSplitBySource(unittest.TestCase):
    def test_source_id(self) -> None:
        flat = "datasets/Lieder/flat/op-12-3"
        self.assertEqual(source_id(f"{flat}-1-2.png,a.tokens"), flat)
        self.assertEqual(source_id(f"{flat}-10-1.png,b.tokens"), flat)
        folder = "datasets/grandstaff/chopin/preludes/prelude28-17"
        self.assertEqual(source_id(f"{folder}/original_m-0-5-pre.jpg,a.tokens"), folder)
        self.assertEqual(source_id(f"{folder}/maj2_down_m-6-9-pre.jpg,a.tokens"), folder)

    def test_scores_are_not_split(self) -> None:
        samples = _samples()
        training, validation = split_by_source(samples, 0.1)
        self.assertEqual(sorted(training + validation), sorted(samples))
        self.assertGreaterEqual(len(validation), int(len(samples) * 0.1))
        self.assertLess(len(validation), len(samples) * 0.2)
        self.assertFalse({source_id(s) for s in training} & {source_id(s) for s in validation})

    def test_order_of_the_index_does_not_matter(self) -> None:
        samples = _samples()
        shuffled = samples.copy()
        random.Random(1).shuffle(shuffled)
        self.assertEqual(
            set(split_by_source(samples, 0.1)[1]), set(split_by_source(shuffled, 0.1)[1])
        )

    def test_no_validation(self) -> None:
        self.assertEqual(split_by_source(_samples(), 0.0), (_samples(), []))


class TestCorruptedImages(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        for patch in (
            mock.patch.object(data_loader, "git_root", folder.name),
            mock.patch.object(data_loader, "_filter_valid_samples", lambda samples: samples),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        for name in ("a", "b", "c"):
            (root / name).mkdir()
            cv2.imwrite(str(root / name / "x.png"), np.full((20, 40, 3), 255, np.uint8))
        (root / "b" / "x.png").write_bytes(b"broken")
        self.samples = [f"{name}/x.png,{name}.tokens\n" for name in ("a", "b", "c")]

    def test_validation_leaves_out_a_corrupted_image(self) -> None:
        validation = load_dataset(self.samples, Config(), val_split=1.0)["validation"]
        self.assertEqual([e["image"] for e in validation.corpus_list], ["a/x.png", "c/x.png"])

    def test_validation_fails_if_nothing_is_readable(self) -> None:
        with self.assertRaises(ValueError):
            load_dataset(self.samples[1:2], Config(), val_split=1.0)

    def test_validation_never_returns_another_sample(self) -> None:
        with self.assertRaises(ValueError):
            DataLoader(self.samples, Config(), is_validation=True)[1]

    def test_training_takes_the_next_sample(self) -> None:
        loader = DataLoader(self.samples, Config())
        self.assertEqual(loader._read_sample(1)[0]["image"], "c/x.png")

    def test_training_fails_if_nothing_is_readable(self) -> None:
        with self.assertRaises(ValueError):
            DataLoader(self.samples[1:2], Config())[0]
