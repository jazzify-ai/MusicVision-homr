import json
import os
import tempfile
import unittest
import xml.etree.ElementTree as ET
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

from homr.jazzify.decoding import BarState, Vocab, build_candidates, log_softmax
from homr.music_xml_generator import XmlGeneratorArguments, generate_xml
from homr.transformer.decoder_inference import PRINTED_OUTPUTS, printed_output_names
from homr.transformer.vocabulary import (
    PRINTED_TUPLETS,
    EncodedSymbol,
    Vocabulary,
    merge_long_rests,
    split_long_rests,
)
from training.transformer.carry_over import carry_over_weights
from training.transformer.training_vocabulary import (
    UNKNOWN,
    check_token_lines,
    read_token_lines,
    read_tokens,
    to_decoder_branches,
    token_lines_to_str,
)

# Sizes of the vocabulary run 94 and all models before it were trained with
OLD_RHYTHMS = 278
OLD_ARTICULATIONS = 89

HEADER = "clef_G2 _ _ _ _ upper\nkeySignature_1 . . . . .\ntimeSignature/4 . . . . .\n"


def to_xml(tokens: list[EncodedSymbol]) -> ET.Element:
    return generate_xml(XmlGeneratorArguments(), [tokens], "")


def sextuplet(number: int | None) -> list[EncodedSymbol]:
    notes = "\n".join(["note_24 C5 _ _ _ upper"] * 6)
    symbols = read_token_lines((HEADER + notes + "\nbarline . . . . .").splitlines())
    first = next(s for s in symbols if s.rhythm == "note_24")
    for symbol in symbols:
        symbol.printed_tuplet = None if number is None else 0
    first.printed_tuplet = number
    return symbols


class TestVocabularyOrder(unittest.TestCase):
    def test_new_tokens_are_at_the_end(self) -> None:
        vocab = Vocabulary()
        rhythms, articulations = list(vocab.rhythm), list(vocab.articulation)
        self.assertEqual(rhythms[OLD_RHYTHMS:], [f"multirest_{d}" for d in range(10)])
        self.assertTrue(rhythms[OLD_RHYTHMS - 1].startswith("dynamic_"))
        self.assertTrue(articulations[OLD_ARTICULATIONS - 1].startswith("dynamic_"))
        for token in articulations[OLD_ARTICULATIONS:]:
            self.assertTrue(set(token.split("_")) & {"scoop", "doit", "falloff", "plop"})
            self.assertEqual(token, "_".join(sorted(token.split("_"))))


class TestLongRests(unittest.TestCase):
    def test_round_trip(self) -> None:
        for measures in [1, 2, 10, 11, 28, 100, 130]:
            rest = read_token_lines([f"rest_{measures}m _ _ _ _ upper"])
            digits = split_long_rests(rest)
            self.assertEqual(len(digits), 1 if 2 <= measures <= 10 else len(str(measures)))
            check_token_lines(rest)
            self.assertEqual(merge_long_rests(digits), rest)

    def test_neighbouring_symbols_stay(self) -> None:
        lines = ["rest_28m _ _ _ _ upper", "barline . . . . .", "rest_32m _ _ _ _ upper"]
        symbols = read_token_lines(lines)
        self.assertEqual(merge_long_rests(split_long_rests(symbols)), symbols)
        self.assertEqual(token_lines_to_str(symbols).splitlines(), lines)

    def test_stuck_decoder_is_limited(self) -> None:
        stuck = [EncodedSymbol("multirest_9")] * 50
        self.assertEqual([s.rhythm for s in merge_long_rests(stuck)], ["rest_999m"])
        self.assertEqual(merge_long_rests([EncodedSymbol("multirest_0")]), [])

    def test_labels_and_xml(self) -> None:
        symbols = read_token_lines(
            (HEADER + "rest_28m _ _ _ _ upper\nbarline . . . . .").split("\n")
        )
        branches = to_decoder_branches(symbols)
        names = list(Vocabulary().rhythm)
        tokens = [names[i] for i in branches.rhythms[4:7].tolist()]
        self.assertEqual(tokens, ["multirest_2", "multirest_8", "barline"])
        xml = to_xml(symbols)
        self.assertEqual(xml.findtext(".//multiple-rest"), "28")
        self.assertEqual(len(xml.findall(".//measure")), 28)

    def test_bar_with_digits_has_no_length(self) -> None:
        state = BarState()
        state.add("multirest_2", "upper")
        state.add("multirest_8", "upper")
        self.assertIsNone(state.add("barline", "upper"))


class TestPrintedMarks(unittest.TestCase):
    def read(self, tokens: str, marks: dict | None) -> list[EncodedSymbol]:
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "staff.tokens")
            with open(path, "w", encoding="utf-8") as f:
                f.write(tokens)
            if marks is not None:
                with open(path.replace(".tokens", ".marks.json"), "w", encoding="utf-8") as f:
                    json.dump(marks, f)
            return read_tokens(path)

    def test_labels_move_with_the_digits_of_a_rest(self) -> None:
        tokens = "rest_28m _ _ _ _ upper\nnote_24 C5 _ _ _ upper\nnote_24 D5 b _ _ upper"
        marks = {"printed_accidentals": [2], "tuplets": [[1, 6]]}
        branches = to_decoder_branches(self.read(tokens, marks))
        accidentals, tuplets = branches.printed_accidentals, branches.printed_tuplets
        self.assertEqual(accidentals[:6].tolist(), [UNKNOWN, UNKNOWN, UNKNOWN, 0, 1, UNKNOWN])
        self.assertEqual(tuplets[3:5].tolist(), [PRINTED_TUPLETS.index(6), 0])
        self.assertEqual(len(accidentals), len(branches.rhythms))
        self.assertEqual(len(tuplets), len(branches.rhythms))

    def test_chord_does_not_guess_the_note(self) -> None:
        tokens = "note_4 E5 _ _ _ upper&note_4 C5 # _ _ upper\nnote_4 C5 # _ _ upper"
        symbols = self.read(tokens, {"printed_accidentals": [0], "tuplets": []})
        found = [s.printed_accidental for s in symbols if s.rhythm != "chord"]
        self.assertEqual(found, [None, None, False])

    def test_unknown_without_the_file(self) -> None:
        branches = to_decoder_branches(self.read("note_4 C5 # _ _ upper", None))
        self.assertEqual(set(branches.printed_accidentals.tolist()), {UNKNOWN})
        self.assertEqual(set(branches.printed_tuplets.tolist()), {UNKNOWN})


class TestMusicXml(unittest.TestCase):
    def test_marks(self) -> None:
        lines = HEADER + "\n".join(
            f"note_4 C5 _ {mark} _ upper"
            for mark in ["scoop", "accent_falloff", "doit", "fermata_plop"]
        )
        xml = to_xml(read_token_lines(lines.splitlines()))
        found = [e.tag for a in xml.findall(".//articulations") for e in a]
        self.assertEqual(found, ["scoop", "accent", "falloff", "doit", "plop"])

    def test_accidental_only_if_printed(self) -> None:
        lines = HEADER + "note_4 F5 # _ _ upper\nnote_4 F5 _ _ _ upper\nnote_2 F5 # _ _ upper"
        symbols = read_token_lines(lines.splitlines())
        self.assertEqual(to_xml(symbols).findall(".//accidental"), [])
        for symbol, printed in zip(symbols[3:], [True, True, False], strict=True):
            symbol.printed_accidental = printed
        found = [e.text for e in to_xml(symbols).findall(".//accidental")]
        self.assertEqual(found, ["sharp", "natural"])

    def test_sextuplet(self) -> None:
        cases = [(None, ("3", "2"), 2), (3, ("3", "2"), 2), (6, ("6", "4"), 1)]
        for number, ratio, groups in cases:
            xml = to_xml(sextuplet(number))
            ratios = {
                (m.findtext("actual-notes"), m.findtext("normal-notes"))
                for m in xml.findall(".//time-modification")
            }
            self.assertEqual(ratios, {ratio})
            self.assertEqual(len(xml.findall(".//tuplet[@type='start']")), groups)
            self.assertEqual(len(xml.findall(".//tuplet[@type='stop']")), groups)


class TestOlderModels(unittest.TestCase):
    def test_smaller_outputs(self) -> None:
        v = Vocabulary()
        vocab = Vocab(v.rhythm, v.pitch, v.lift, v.articulation, v.slur, v.position)
        rng = np.random.default_rng(1)
        sizes = {
            "rhythm": OLD_RHYTHMS,
            "pitch": len(v.pitch),
            "lift": len(v.lift),
            "position": len(v.position),
            "articulation": OLD_ARTICULATIONS,
            "slur": len(v.slur),
        }
        heads = {name: log_softmax(rng.normal(size=size)) for name, size in sizes.items()}
        heads["articulation"][v.articulation["fermata"]] = 5.0  # gated, needs a replacement
        found = build_candidates(vocab, heads, consistent=True, top_k=5, ornament_min_prob=1000.0)
        self.assertTrue(all(c.articulation < OLD_ARTICULATIONS for c in found))

    def test_printed_outputs_are_optional(self) -> None:
        def session(names: list[str]) -> Any:
            return SimpleNamespace(get_outputs=lambda: [SimpleNamespace(name=n) for n in names])

        self.assertEqual(printed_output_names(session(["out_rhythms"])), [])
        names = ["out_rhythms", *PRINTED_OUTPUTS]
        self.assertEqual(printed_output_names(session(names)), PRINTED_OUTPUTS)


class _Net(torch.nn.Module):
    def __init__(self, tokens: int, printed: bool, dim: int = 8) -> None:
        super().__init__()
        self.rhythm_emb: Any = torch.nn.Module()
        self.rhythm_emb.emb = torch.nn.Embedding(tokens, dim)
        self.to_logits_rhythm = torch.nn.Linear(dim, tokens)
        self.to_logits_lift = torch.nn.Linear(dim, 7)
        if printed:
            self.to_logits_printed_tuplets = torch.nn.Linear(dim, 8)


def _model(tokens: int, printed: bool) -> Any:
    model: Any = torch.nn.Module()
    model.decoder = torch.nn.Module()
    model.decoder.net = _Net(tokens, printed)
    model.decoder.note_mask = torch.nn.Parameter(torch.zeros(tokens))
    return model


class TestCarryOver(unittest.TestCase):
    def test_same_choice_as_before(self) -> None:
        torch.manual_seed(1)
        old, new = _model(20, False), _model(30, True)
        state, report = carry_over_weights(old.state_dict(), new)
        new.load_state_dict(state, strict=True)
        self.assertEqual(report["grown"]["decoder.net.to_logits_rhythm.weight"], (20, 30))
        x = torch.randn(500, 8)
        before = old.decoder.net.to_logits_rhythm(x)
        after = new.decoder.net.to_logits_rhythm(x)
        self.assertTrue(torch.allclose(before, after[:, :20], atol=1e-5))
        self.assertTrue(torch.equal(before.argmax(-1), after.argmax(-1)))

    def test_other_differences_are_an_error(self) -> None:
        state = _model(20, False).state_dict()
        state["decoder.net.to_logits_lift.weight"] = torch.zeros(5, 8)
        with self.assertRaises(ValueError):
            carry_over_weights(state, _model(30, True))
        with self.assertRaises(ValueError):
            carry_over_weights(_model(30, False).state_dict(), _model(20, True))


if __name__ == "__main__":
    unittest.main()
