import os
import unittest
from collections import defaultdict
from typing import Any
from unittest import mock

import torch
from transformers import Trainer

from training.transformer.metrics import BRANCHES, LOSS_COMPONENTS, HomrTrainer

INPUT_NAMES = ["rhythms", "pitchs", "lifts", "positions", "articulations", "slurs"]


def _trainer(distributed: bool = False) -> HomrTrainer:
    trainer = HomrTrainer.__new__(HomrTrainer)
    trainer._distribute = mock.Mock(enabled=distributed)
    trainer._eval_loss_sum = defaultdict(float)
    trainer._eval_loss_count = defaultdict(int)
    trainer._acc_correct = defaultdict(int)
    trainer._acc_total = defaultdict(int)
    trainer._rhythm_map = torch.tensor([False, True, True])
    return trainer


def _batch(labels: dict[str, list[int]]) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Every branch predicts class 1 for the three tokens, labels default to ignored ones."""
    logits = torch.nn.functional.one_hot(torch.ones(1, 3, dtype=torch.long), 3).float()
    inputs = {n: torch.tensor([[0, *labels.get(n, [-100, -100, -100])]]) for n in INPUT_NAMES}
    inputs["mask"] = torch.ones(1, 4, dtype=torch.bool)
    return {"logits": [logits] * len(BRANCHES)}, inputs


def _evaluate(trainer: HomrTrainer, *batches: dict[str, list[int]]) -> dict[str, float]:
    def loop(*_args: Any, **_kwargs: Any) -> Any:
        for labels in batches:
            for component in LOSS_COMPONENTS:
                trainer._eval_loss_sum[component] += 1.0
                trainer._eval_loss_count[component] += 1
            trainer._accumulate_accuracy(*_batch(labels))
        return mock.Mock(metrics={})

    with mock.patch.object(Trainer, "evaluation_loop", side_effect=loop):
        result: dict[str, float] = trainer.evaluation_loop().metrics
        return result


class TestMetrics(unittest.TestCase):
    first = {"rhythms": [1, 1, 2], "pitchs": [1, 2, 2]}
    second = {"rhythms": [1, 0, 1], "slurs": [1, 1, 0]}

    def test_pitch_details_do_not_change_the_overall_accuracy(self) -> None:
        plain = _evaluate(_trainer(), self.first)
        with mock.patch.dict(os.environ, {"DEBUG_PITCH_RHYTHM_ACCURACY": "1"}):
            detailed = _evaluate(_trainer(), self.first)
        self.assertIn("eval_pitch_posRhy_accuracy", detailed)
        self.assertNotIn("eval_pitch_posRhy_accuracy", plain)
        self.assertEqual(plain["eval_accuracy"], 3 / 6)
        self.assertEqual(plain["eval_accuracy"], detailed["eval_accuracy"])

    def test_processes_with_different_labels_reduce_the_same_arrays(self) -> None:
        sent: list[list[torch.Tensor]] = []
        for batch in (self.first, self.second):
            calls: list[torch.Tensor] = []
            with (
                mock.patch.object(torch.cuda, "current_device", return_value="cpu"),
                mock.patch.object(
                    torch.distributed,
                    "all_reduce",
                    side_effect=lambda t, op, calls=calls: calls.append(t.clone()),
                ),
            ):
                _evaluate(_trainer(distributed=True), batch)
            sent.append(calls)
        self.assertEqual([len(t) for t in sent[0]], [len(t) for t in sent[1]])

        totals = [a + b for a, b in zip(*sent, strict=True)]
        with (
            mock.patch.object(torch.cuda, "current_device", return_value="cpu"),
            mock.patch.object(
                torch.distributed, "all_reduce", side_effect=lambda t, op: t.copy_(totals.pop(0))
            ),
        ):
            reduced = _evaluate(_trainer(distributed=True), self.first)
        self.assertEqual(reduced, _evaluate(_trainer(), self.first, self.second))

    def test_branch_without_tokens_is_not_reported(self) -> None:
        self.assertNotIn("eval_lift_accuracy", _evaluate(_trainer(), self.first))
