import tempfile
import threading
import unittest
import xml.etree.ElementTree as ET
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import cv2
import numpy as np

from homr import main, staff_parsing
from homr.jazzify import clef_key_strip, refinement
from homr.jazzify.decoding import (
    DecodeOptions,
    _make_generate,
    _PageState,
    decoding_experiment,
)
from homr.model import MultiStaff, Staff, StaffPoint
from homr.music_xml_generator import XmlGeneratorArguments
from homr.transformer.configs import Config
from homr.transformer.decoder_inference import ScoreDecoder
from homr.transformer.vocabulary import EncodedSymbol

# The hooks and mocks replace what these modules import, which mypy sees as private
hm: Any = main
parsing: Any = staff_parsing


def _staff(number: int) -> Staff:
    return Staff([StaffPoint(0.0, [10 * i + 100 * number for i in range(5)], 0)])


def _config() -> Any:
    return SimpleNamespace(segnet_use_gpu=False, transformer_use_gpu=False)


class TestOnePageAtATime(unittest.TestCase):
    def test_overlapping_calls_wait_and_restore_the_hooks(self) -> None:
        hooked = [(hm, "parse_staffs"), (parsing, "parse_staff_image")]
        before = [vars(owner)[name] for owner, name in hooked]
        first_is_in, go_on = threading.Event(), threading.Event()
        active: list[str] = []
        seen: list[list[str]] = []

        def process(image_path: str, *_args: Any, **_kwargs: Any) -> str:
            active.append(image_path)
            seen.append(list(active))
            self.assertIsNot(hm.parse_staffs, before[0])
            if image_path == "first":
                first_is_in.set()
                go_on.wait(10)
                active.remove(image_path)
                raise RuntimeError("model failure")
            active.remove(image_path)
            return image_path

        with (
            mock.patch.object(hm, "_process_image", side_effect=process),
            ThreadPoolExecutor() as pool,
        ):
            first = pool.submit(hm.process_image, "first", _config(), XmlGeneratorArguments())
            self.assertTrue(first_is_in.wait(10))
            second = pool.submit(hm.process_image, "second", _config(), XmlGeneratorArguments())
            with self.assertRaises(TimeoutError):
                second.result(0.3)
            go_on.set()
            with self.assertRaises(RuntimeError):
                first.result(10)
            self.assertEqual(second.result(10), "second")
        self.assertEqual(seen, [["first"], ["second"]])
        self.assertEqual([vars(owner)[name] for owner, name in hooked], before)


class TestTitle(unittest.TestCase):
    def _title(self, future: Future[str] | None) -> tuple[str, list[dict[str, Any]]]:
        warnings: list[dict[str, Any]] = []
        return hm._wait_for_title(future, warnings), warnings

    def test_title_is_returned(self) -> None:
        future: Future[str] = Future()
        future.set_result("Airegin")
        self.assertEqual(self._title(future), ("Airegin", []))
        self.assertEqual(self._title(None), ("", []))

    def test_failure_leaves_the_title_empty(self) -> None:
        future: Future[str] = Future()
        future.set_exception(RuntimeError("OCR"))
        self.assertEqual(self._title(future), ("", [{"code": "TITLE_NOT_READ"}]))

    def test_timeout_leaves_the_title_empty(self) -> None:
        future = mock.Mock()
        future.result.side_effect = TimeoutError
        self.assertEqual(self._title(future), ("", [{"code": "TITLE_NOT_READ"}]))
        future.cancel.assert_called_once()


class TestPageResult(unittest.TestCase):
    """The page itself, with the detection and the staff model replaced."""

    def _process(self, symbols: list[EncodedSymbol], title: Future[str]) -> tuple[Any, Any]:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        image_path = str(Path(folder.name) / "page.png")
        image = np.full((200, 200), 255, np.uint8)
        cv2.imwrite(image_path, image)
        detection = hm.DetectionArtifacts(
            multi_staffs=[MultiStaff([_staff(0)], [])],
            processed_image=image,
            debug=mock.Mock(),
            title_future=title,
            bar_line_boxes=[],
            to_input_image=lambda p: p,
        )
        config = mock.Mock(read_staff_positions=False, write_staff_positions=False)
        config.selected_staff = -1
        warnings: list[dict[str, Any]] = []
        with (
            mock.patch.object(hm, "detect_staffs_in_image", return_value=detection),
            mock.patch.object(hm, "repair_systems", side_effect=lambda _debug, rows: rows),
            mock.patch.object(hm.jazzify, "enabled", return_value=False),
            mock.patch.object(parsing, "parse_staff_image", return_value=symbols),
        ):
            path = hm.process_image(image_path, config, XmlGeneratorArguments(), warnings=warnings)
        assert path is not None
        return ET.parse(path).getroot(), warnings  # noqa: S314

    def test_music_survives_a_failed_title(self) -> None:
        title: Future[str] = Future()
        title.set_exception(RuntimeError("OCR"))
        notes = [EncodedSymbol("note_1", "C4", "_", "_", "_", "upper"), EncodedSymbol("barline")]
        xml, warnings = self._process(notes, title)
        self.assertEqual([p.findtext("step") for p in xml.iter("pitch")], ["C"])
        self.assertEqual(warnings, [{"code": "TITLE_NOT_READ"}])

    def test_page_without_any_symbols_is_not_a_result(self) -> None:
        title: Future[str] = Future()
        title.set_result("")
        with self.assertRaises(hm.NoMusicFoundError):
            self._process([], title)


def _bar(pitch: str) -> list[EncodedSymbol]:
    return [EncodedSymbol("note_1", pitch, "_", "_", "_", "upper"), EncodedSymbol("barline")]


class TestUnreadStaffs(unittest.TestCase):
    def _parse(
        self, readings: list[list[EncodedSymbol]], complete: bool = True
    ) -> tuple[list[list[str]], list[dict[str, Any]]]:
        """Three systems with two parts, the readings are in the order of the parts."""
        rows = [MultiStaff([_staff(2 * i), _staff(2 * i + 1)], []) for i in range(3)]
        warnings: list[dict[str, Any]] = []
        with (
            mock.patch.object(parsing, "parse_staff_image", side_effect=readings),
            mock.patch.object(parsing, "reached_end_of_staff", return_value=complete),
        ):
            voices = parsing.parse_staffs(
                mock.Mock(), rows, np.zeros((600, 100)), Config(), warnings=warnings
            )
        return [[s.rhythm for s in v if s.rhythm != "newline"] for v in voices], warnings

    def test_staff_without_result_keeps_its_measures(self) -> None:
        readings = [_bar("C4"), [], _bar("E4"), *(_bar("C3") + _bar("D3") for _ in range(3))]
        voices, warnings = self._parse(readings)
        bar, rest = ["note_1", "barline"], ["measureRest", "barline"]
        self.assertEqual(voices[0], bar + rest + rest + bar)
        self.assertEqual(voices[1], bar * 6)
        self.assertEqual(
            warnings, [{"code": "STAFF_NOT_READ", "staff_index": 1, "system": 1, "part": 0}]
        )

    def test_nothing_read(self) -> None:
        voices, warnings = self._parse([[]] * 6)
        self.assertEqual(voices, [[], []])
        self.assertEqual(len(warnings), 6)

    def test_staff_cut_off_at_the_maximum_length(self) -> None:
        _, warnings = self._parse([_bar("C4")] * 6, complete=False)
        self.assertEqual([w["code"] for w in warnings], ["STAFF_CUT_OFF"] * 6)


class _Session:
    """Reads a quarter note at every step, and the end of the staff at the step end_at."""

    def __init__(self, config: Config, end_at: int | None) -> None:
        self.config, self.end_at = config, end_at
        self.step = 0

    def io_binding(self) -> Any:
        return self

    def bind_cpu_input(self, name: str, value: Any) -> None:
        if name == "cache_len":
            self.step = int(value[0])

    def bind_output(self, *_args: Any) -> None: ...

    def run_with_iobinding(self, iobinding: Any) -> None: ...

    def get_outputs(self) -> list[Any]:
        c = self.config
        rhythm = c.eos_token if self.step == self.end_at else c.rhythm_vocab["note_4"]
        outputs = []
        for vocab, token in (
            (c.rhythm_vocab, rhythm),
            (c.pitch_vocab, c.pitch_vocab["C4"]),
            (c.lift_vocab, c.lift_vocab["_"]),
            (c.position_vocab, c.position_vocab["upper"]),
            (c.articulation_vocab, c.articulation_vocab["_"]),
            (c.slur_vocab, c.slur_vocab["_"]),
        ):
            logits = np.zeros((1, 1, max(vocab.values()) + 1), np.float32)
            logits[0, 0, token] = 50
            outputs.append(mock.Mock(numpy=mock.Mock(return_value=logits)))
        outputs.append(mock.Mock(numpy=mock.Mock(return_value=np.zeros(2))))
        return outputs


class TestEndOfStaff(unittest.TestCase):
    def test_decoders_tell_if_they_reached_the_end(self) -> None:
        page = _PageState()
        page.staffs.append({})
        jazzify = _make_generate(DecodeOptions(consistent_heads=True, beam_width=3), page, {})
        for generate in (ScoreDecoder.generate, jazzify):
            for end_at, length in ((3, 3), (None, 6), (1, 1)):
                config = Config()
                config.max_seq_len = 6
                session: Any = _Session(config, end_at)
                decoder = ScoreDecoder(session, False, False, config)
                with mock.patch.object(decoder, "init_cache", return_value=([], [], [])):
                    symbols = generate(
                        decoder, np.array([[1]]), np.array([[0]]), context=np.zeros((1, 2, 4))
                    )
                self.assertEqual(len(symbols), length)
                self.assertEqual(decoder.reached_end, end_at is not None)


class TestCarriedKey(unittest.TestCase):
    """A staff is (key it reads, if the key is printed, if its strip can be cut out)."""

    def _run(self, staffs: list[tuple[int, bool, bool]], carry: dict[str, Any]) -> list[Any]:
        """Returns (pass, forced key, pasted strip) for each staff without a printed key."""
        rows = [MultiStaff([_staff(i)], []) for i in range(len(staffs))]
        used: list[Any] = []
        pass_name = ["reference"]

        def parse_staff_image(_debug: Any, index: int, *_args: Any) -> list[EncodedSymbol]:
            image = np.full((4, 4), index)
            parsing.parse_staff_tromr(staff_image=image, staff=None, config=None)
            key = staffs[index][0]
            note = EncodedSymbol("note_4", "C4", coordinates=(50.0, 5.0))
            return [EncodedSymbol("clef_G2"), EncodedSymbol(f"keySignature_{key}"), note]

        def paste(_image: Any, strip: Any) -> None:
            used.append((pass_name[0], strip))

        def parse_staffs(*_args: Any, **kwargs: Any) -> list[Any]:
            # The reference pass must not report anything
            pass_name[0] = "reference" if kwargs["warnings"] is None else "final"
            for index, row in enumerate(rows):
                parsing.parse_staff_image(None, index, row.staffs[0], None, None, None)
            return []

        def extract(image: Any, _end: float) -> str | None:
            index = int(image[0, 0])
            return f"strip of {staffs[index][0]}" if staffs[index][2] else None

        options = DecodeOptions(
            carry_clef_key=True, beam_width=2, bar_penalty=1.0, paste_clef_key=True
        )
        fake_main: Any = SimpleNamespace(
            predict_symbols=lambda: SimpleNamespace(clefs_keys=["box"]), parse_staffs=None
        )
        printed = {id(row.staffs[0]): s[1] for row, s in zip(rows, staffs, strict=True)}
        with (
            mock.patch.object(parsing, "parse_staff_image", parse_staff_image),
            mock.patch.object(parsing, "parse_staff_tromr", lambda **_kwargs: []),
            mock.patch.object(parsing, "parse_staffs", parse_staffs),
            mock.patch.object(clef_key_strip, "extract_strip", extract),
            mock.patch.object(clef_key_strip, "paste_strip", paste),
            mock.patch.object(clef_key_strip, "staff_lines", lambda _i: np.arange(5) * 10.0),
            mock.patch.object(
                refinement, "_leading_clef_key_anchor", lambda _box, s: printed[id(s)]
            ),
            decoding_experiment(fake_main, options, carry) as evidence,
        ):
            fake_main.predict_symbols()
            fake_main.parse_staffs(None, rows, warnings=[])
        for record in evidence["staffs"]:
            used.append(record["forced_prefix"])
        return used

    def test_strip_of_another_key_is_dropped(self) -> None:
        carry: dict[str, Any] = {}
        used = self._run([(2, True, True), (-3, True, False), (-3, False, False)], carry)
        self.assertEqual(used, [None, None, ["clef_G2", "keySignature_-3"]])
        self.assertEqual(carry["clef_key"], ["clef_G2", "keySignature_-3"])
        self.assertIsNone(carry["clef_key_strip"])

    def test_strip_of_the_same_key_is_kept(self) -> None:
        carry: dict[str, Any] = {}
        used = self._run([(2, True, True), (2, True, False), (2, False, False)], carry)
        self.assertEqual(used[:2], [("reference", "strip of 2"), ("final", "strip of 2")])

    def test_both_passes_start_with_the_key_of_the_previous_page(self) -> None:
        carry = {"clef_key": ["clef_G2", "keySignature_2"], "clef_key_strip": "strip of 2"}
        used = self._run([(2, False, False), (-3, True, True)], carry)
        self.assertEqual(used[:2], [("reference", "strip of 2"), ("final", "strip of 2")])
        self.assertEqual(used[2], ["clef_G2", "keySignature_2"])
        self.assertEqual(carry["clef_key_strip"], "strip of -3")
