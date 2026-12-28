import unittest
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from homr.accidentals import add_display_accidentals
from homr.model import Staff, StaffPoint
from homr.music_xml_generator import XmlGeneratorArguments, generate_xml
from homr.octave_lines import apply_octave_lines, find_octave_lines, mark_octave_lines
from homr.point_mapping import identity
from homr.transformer.vocabulary import EncodedSymbol
from homr.type_definitions import NDArray

SPACE = 12
STAFF = (60.0, 200.0, 900.0, 200.0 + 4 * SPACE)


def _page(text: str, y: int, x1: int = 300, x2: int = 600) -> NDArray:
    """One staff with text at x1 and dashes from there to x2, at height y."""
    page = np.full((420, 960), 255, np.uint8)
    for i in range(5):
        cv2.line(page, (60, 200 + i * SPACE), (900, 200 + i * SPACE), 0, 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(page, text, (x1, y + 8), font, 0.8, 0, 1, cv2.LINE_AA)
    start = x1 + cv2.getTextSize(text, font, 0.8, 1)[0][0] + 6
    for x in range(start, x2, 14):
        cv2.line(page, (x, y), (x + 7, y), 0, 1)
    return page


def _staff(y: float = 200) -> Staff:
    points = [StaffPoint(x, [y + i * SPACE for i in range(5)], 0) for x in (60.0, 900.0)]
    return Staff(points)


def _note(pitch: str, x: float, staff: Staff, lift: str = "_") -> EncodedSymbol:
    symbol = EncodedSymbol("note_4", pitch, lift, "_", "_", "upper")
    symbol.image_coordinates = (x, 220.0)
    symbol.staff = staff
    return symbol


class TestOctaveLines(unittest.TestCase):

    def test_finds_line_above(self) -> None:
        (line,) = find_octave_lines(_page("8", 150), [STAFF])
        self.assertEqual((line.staff, line.shift), (0, 1))
        self.assertAlmostEqual(line.x1, 300, delta=SPACE)
        self.assertAlmostEqual(line.x2, 600, delta=1.5 * SPACE)

    def test_finds_line_below(self) -> None:
        (line,) = find_octave_lines(_page("8", 300), [STAFF])
        self.assertEqual((line.staff, line.shift), (0, -1))

    def test_clear_lines_decide_for_a_line_between_two_staffs(self) -> None:
        # 60 px below the first staff, 90 px above the second: 8va on its own ...
        between = _page("8", 308)
        page = np.vstack([between[:340], _page("8", 285)[142:]])
        lower = (60.0, 398.0, 900.0, 398.0 + 4 * SPACE)
        alone = np.vstack([between[:340], np.full((278, 960), 255, np.uint8)])
        self.assertEqual([f.shift for f in find_octave_lines(alone, [STAFF, lower])], [1])
        # ... but 8vb on a page whose other line is clearly 8vb.
        found = find_octave_lines(page, [STAFF, lower])
        self.assertEqual([(f.staff, f.shift) for f in found], [(0, -1), (1, -1)])

    def test_ignores_dashes_after_other_text(self) -> None:
        for text in ("B", "3", "Lay Back", "rit."):
            self.assertEqual(find_octave_lines(_page(text, 150), [STAFF]), [], text)

    def test_marks_only_notes_under_the_line(self) -> None:
        staff, other = _staff(), _staff(600)
        notes = [_note("C5", x, staff) for x in (200, 310, 450, 590, 700)]
        elsewhere = _note("C5", 450, other)
        page = np.vstack([_page("8", 150), np.full((400, 960), 255, np.uint8)])
        mark_octave_lines(page, [staff, other], [[*notes, elsewhere]], identity)
        self.assertEqual([n.octave_line for n in notes], [None, "0:1", "0:1", "0:1", None])
        self.assertIsNone(elsewhere.octave_line)

    def test_writes_sounding_octave_and_octave_shift(self) -> None:
        staff = _staff()
        notes = [_note("F5", 200, staff, "#"), *(_note("F5", x, staff, "#") for x in (310, 450))]
        notes.append(_note("F5", 700, staff, "#"))
        for note in notes[1:3]:
            note.octave_line = "0:1"
        symbols = [
            EncodedSymbol("clef_G2", "_", "_", "_", "_", "upper"),
            EncodedSymbol("keySignature_0"),
            EncodedSymbol("timeSignature/4"),
            *notes,
            EncodedSymbol("barline"),
        ]
        root = generate_xml(XmlGeneratorArguments(), [symbols], "")
        add_display_accidentals(root)
        self.assertEqual(apply_octave_lines(root), 2)

        self.assertEqual([o.text for o in root.iter("octave")], ["5", "6", "6", "5"])
        # The accidental follows the printed notes: shown once, on the first F.
        self.assertEqual(
            [n.find("accidental") is not None for n in root.iter("note")][1:], [False] * 3
        )
        measure = root.find("part/measure")
        assert measure is not None
        order = [
            shift.get("type") if shift is not None else "note"
            for element in measure
            if element.tag == "note" or element.find(".//octave-shift") is not None
            for shift in [element.find(".//octave-shift")]
        ]
        self.assertEqual(order, ["note", "down", "note", "note", "stop", "note"])
        self.assertNotIn(b"homr-", ET.tostring(root))
