"""Octave lines (8va, 8vb): find the printed line, mark the notes under it, write them to MusicXML.

The model reads notes where they are printed and has no symbol for the line, which usually lies
outside the staff image it is given. The line is therefore found on the page itself: an "8"
followed by evenly spaced dashes above or below a staff.

Not found: solid lines, "8va" without a line, 15ma, and lines of grand staffs.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Iterable
from dataclasses import dataclass

import cv2
import numpy as np

from homr.model import Staff
from homr.point_mapping import PointMapping
from homr.transformer.vocabulary import EncodedSymbol
from homr.type_definitions import NDArray

Box = tuple[float, float, float, float]

# Set by the MusicXML generator on the notes and rests of a line, removed by apply_octave_lines.
OCTAVE_LINE_ATTRIBUTE = "homr-octave-line"
# A line this much closer to the staff above it than to the one below it is an 8vb line.
CLEARLY_BELOW = 0.45
# The second one is for pages where 8vb lines are common: closer to the staff above is enough.
BELOW_RATIOS = (CLEARLY_BELOW, 1)


@dataclass(frozen=True)
class OctaveLine:
    staff: int
    x1: float
    x2: float
    y: float
    shift: int  # +1: sounds an octave higher than printed (8va), -1: lower (8vb)
    dashes: int
    has_eight: bool
    below_to_above: float  # distance to the staff above the line / to the staff below it


def _has_waist(ink: NDArray) -> bool:
    """The left edge of an 8 bends in at the middle; that of a B is straight."""
    rows = np.flatnonzero(ink.any(axis=1))
    if len(rows) < 8:
        return False
    left = ink[rows[0] : rows[-1] + 1].argmax(axis=1).astype(float)
    n = len(left)
    top, bottom = (
        int(left[n // 8 : n * 3 // 8].argmin()) + n // 8,
        int(left[n * 5 // 8 : n * 7 // 8].argmin()) + n * 5 // 8,
    )
    middle = np.arange(n * 3 // 8, n * 5 // 8 + 1)
    chord = left[top] + (left[bottom] - left[top]) * (middle - top) / (bottom - top)
    return float((left[middle] - chord).max()) >= 0.035 * n


def _is_eight(gray: NDArray) -> bool:
    """Two holes, one above the other, at some threshold (small prints close up at others)."""
    big = cv2.copyMakeBorder(
        cv2.resize(gray, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC),
        6,
        6,
        6,
        6,
        cv2.BORDER_REPLICATE,
    )
    otsu, _ = cv2.threshold(big, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = np.percentile(big, 90)
    readings = [
        (big < level).astype(np.uint8)
        for level in (otsu, otsu * 0.75, otsu * 0.5, min(250, otsu * 1.2), (otsu + bright) / 2)
    ]
    for glyph in readings:
        contours, tree = cv2.findContours(glyph, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if tree is None:
            continue
        holes = [
            cv2.boundingRect(c)
            for c, t in zip(contours, tree[0], strict=True)
            if t[3] >= 0 and cv2.contourArea(c) >= 6
        ]
        reach = glyph.shape[0] // 5
        for a in holes:
            for b in holes:
                if (
                    b[1] >= a[1] + a[3]
                    and min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]) > -0.3 * min(a[2], b[2])
                    and b[1] - a[1] - a[3] < 1.2 * max(a[3], b[3])
                ):
                    # Only the columns around the holes, so the brackets of "(8)" do not count.
                    x1, x2 = max(0, min(a[0], b[0]) - reach), max(a[0] + a[2], b[0] + b[2]) + reach
                    if _has_waist(glyph[max(0, a[1] - reach) : b[1] + b[3] + reach, x1:x2]):
                        return True
    return False


def _nearest_staff(
    x1: float, x2: float, y: float, staffs: list[Box], space: float, below_ratio: float
) -> tuple[int, int, float] | None:
    """The staff a line belongs to, its shift, and how close the line hugs the staff above."""
    beside = [(i, s) for i, s in enumerate(staffs) if x2 > s[0] and x1 < s[2]]
    up = min(((s[1] - y, i) for i, s in beside if y < s[1]), default=(1e9, -1))
    down = min(((y - s[3], i) for i, s in beside if y > s[3]), default=(1e9, -1))
    ratio = down[0] / up[0]
    # 8va lines sit high, above ledger-line notes and often above the chord symbols, so the
    # line belongs to the staff below it unless it hugs the staff above.
    is_below = ratio < below_ratio and down[0] < 9 * space
    distance, staff = down if is_below else up
    if distance > 11 * space:
        return None
    return staff, -1 if is_below else 1, ratio


@dataclass(frozen=True)
class _DashedLine:
    """A line on the page, not assigned to a staff yet."""

    start: float  # of the "8" if there is one, otherwise of the dashes
    x1: float
    x2: float
    y: float
    dashes: int
    has_eight: bool


def _dashed_lines(
    gray: NDArray, staffs: list[Box], space: float, contrast: int
) -> list[_DashedLine]:
    block = max(15, int(space * 4) | 1)
    ink = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, block, contrast
    )
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    x, y, w, h = (stats[:, i].astype(float) for i in range(4))
    cy = y + h / 2
    dash = (w >= 0.22 * space) & (w <= 2.4 * space) & (h <= max(3, 0.5 * space)) & (w >= 0.8 * h)
    dash[0] = False
    ids = np.flatnonzero(dash)
    inside = np.zeros(len(ids), bool)  # staff-line fragments
    for s in staffs:
        inside |= (
            (cy[ids] > s[1] - 0.3 * space)
            & (cy[ids] < s[3] + 0.3 * space)
            & (x[ids] < s[2])
            & (x[ids] + w[ids] > s[0])
        )
    ids = ids[~inside]
    ids = ids[np.argsort(x[ids])]
    starts = x[ids]
    used: set[int] = set()
    runs: list[list[int]] = []
    for first in ids.tolist():
        if first in used:
            continue
        run = [first]
        for k in range(int(np.searchsorted(starts, x[first], side="right")), len(ids)):
            j = int(ids[k])
            last = run[-1]
            gap = x[j] - (x[last] + w[last])
            if gap > 1.8 * space:
                break
            if j in used or gap < 1 or abs(cy[j] - cy[last]) > 0.22 * space:
                continue
            run.append(j)
        if len(run) < 2:
            continue
        widths = w[run]
        gaps = x[run[1:]] - x[run[:-1]] - widths[:-1]
        # The last dash is often cut short or joined to the hook.
        inner = widths[:-1] if len(run) > 3 else widths
        if len(run) > 2 and (
            inner.std() > 0.3 * inner.mean() + 1 or gaps.std() > 0.35 * gaps.mean() + 1
        ):
            continue
        if len(run) < 4 and (widths < 1.6 * h[run]).any():  # "= c." is not a line
            continue
        used.update(run)
        runs.append(run)

    # A slur, chord symbol or note that crosses the line hides a few dashes: join the pieces.
    runs.sort(key=lambda r: x[r[0]])
    joined: list[list[int]] = []
    for run in runs:
        for other in reversed(joined):
            gap = x[run[0]] - (x[other[-1]] + w[other[-1]])
            alike = 0.6 < np.median(w[run]) / np.median(w[other]) < 1.7
            if (
                len(other) > 2
                and 0 < gap < 9 * space
                and abs(cy[run[0]] - cy[other[-1]]) < 0.3 * space
                and alike
            ):
                other.extend(run)
                break
        else:
            joined.append(list(run))

    found = []
    paper, black = np.percentile(gray, 60), np.percentile(gray, 2)
    for run in joined:
        darkest = [
            gray[int(y[i]) : int(y[i] + h[i]), int(x[i]) : int(x[i] + w[i])].min() for i in run
        ]
        if paper - np.median(darkest) < 0.3 * (paper - black):  # specks and stains
            continue
        rx1, rx2, ry = x[run[0]], x[run[-1]] + w[run[-1]], float(np.median(cy[run]))
        around = gray[max(0, int(ry - space)) : int(ry + space) + 1, int(rx1) : int(rx2) + 1]
        if np.median(around) < paper - 0.25 * (paper - black):  # a photo, not paper
            continue
        if all(_nearest_staff(rx1, rx2, ry, staffs, space, r) is None for r in BELOW_RATIOS):
            continue
        near = np.flatnonzero(
            (x + w <= rx1 + 0.5 * space)
            & (x + w >= rx1 - 5.5 * space)
            & (h >= 0.7 * space)
            & (h <= 2.8 * space)
            & (w >= 0.35 * space)
            & (w <= 5 * space)
            & (cy > ry - 1.6 * space)
            & (cy < ry + 1.6 * space)
        )
        eights = [
            i
            for i in near
            if i
            and _is_eight(
                # Thin strokes at the top and bottom of the 8 can be missing in ink.
                gray[
                    max(0, int(y[i] - 0.3 * space)) : int(y[i] + h[i] + 0.3 * space),
                    max(0, int(x[i] - 0.15 * space)) : int(x[i] + w[i] + 0.15 * space),
                ]
            )
        ]
        # "Lay Back - - -", "Break ....": a look-alike in a word has letters
        # before it or many after it.
        letters = np.flatnonzero(
            (h >= 0.4 * space)
            & (h <= 2.8 * space)
            & (w >= 0.5 * space)
            & (w <= 5 * space)
            & (cy > ry - 1.6 * space)
            & (cy < ry + 1.6 * space)
        )
        eights = [
            i
            for i in eights
            if not any(
                -0.2 * space < x[i] - (x[j] + w[j]) < 0.55 * space
                and abs(y[i] + h[i] - y[j] - h[j]) < 0.5 * space
                for j in letters
                if j != i
            )
            and sum(x[i] + 0.5 * w[i] < x[j] and x[j] + w[j] <= rx1 + 0.3 * space for j in letters)
            <= 2
        ]
        start = min((x[i] for i in eights), default=rx1)
        found.append(_DashedLine(float(start), float(rx1), float(rx2), ry, len(run), bool(eights)))
    return found


def _longest_readings(
    readings: list[list[_DashedLine]], staffs: list[Box], space: float, below_ratio: float
) -> list[OctaveLine]:
    found: list[OctaveLine] = []
    for lines in readings:
        for dashed in lines:
            placed = _nearest_staff(dashed.x1, dashed.x2, dashed.y, staffs, space, below_ratio)
            if placed is None:
                continue
            staff, shift, distance_ratio = placed
            line = OctaveLine(
                staff,
                dashed.start,
                dashed.x2,
                dashed.y,
                shift,
                dashed.dashes,
                dashed.has_eight,
                distance_ratio,
            )
            same = [
                f
                for f in found
                if f.staff == line.staff
                and f.shift == line.shift
                and abs(f.y - line.y) < space
                and min(f.x2, line.x2) > max(f.x1, line.x1)
            ]
            best = max([*same, line], key=lambda f: (f.has_eight, f.x2 - f.x1))
            if best is line:
                found = [f for f in found if f not in same] + [line]
    return found


def find_octave_lines(gray: NDArray, staffs: list[Box]) -> list[OctaveLine]:
    """``staffs``: boxes (x1, y1, x2, y2) spanning the five staff lines, top to bottom."""
    if not staffs:
        return []
    space = float(np.median([(s[3] - s[1]) / 4 for s in staffs]))
    # Faint dashes need a low threshold, thick dots close together a high one:
    # keep the longest reading.
    readings = [_dashed_lines(gray, staffs, space, contrast) for contrast in (14, 7, 30)]
    clearly_below, any_below = BELOW_RATIOS
    found = _longest_readings(readings, staffs, space, clearly_below)
    # On crowded pages 8vb lines sit almost halfway between two staffs: follow the clear lines.
    clear = [f.shift for f in found if f.has_eight and not CLEARLY_BELOW <= f.below_to_above < 1]
    if clear.count(-1) > clear.count(1):
        found = _longest_readings(readings, staffs, space, any_below)

    # Without an "8", only a line carried over from the end of the previous staff counts.
    accepted = [f for f in found if f.has_eight]
    for f in sorted(found, key=lambda f: f.staff):
        if (
            not f.has_eight
            and f.dashes >= 5
            and f.x1 < staffs[f.staff][0] + 12 * space
            and any(
                a.staff == f.staff - 1
                and a.shift == f.shift
                and a.x2 > staffs[a.staff][2] - 4 * space
                for a in accepted
            )
        ):
            accepted.append(f)
    return sorted(accepted, key=lambda f: (f.staff, f.x1))


def mark_octave_lines(
    gray: NDArray,
    staffs: Iterable[Staff],
    voices: list[list[EncodedSymbol]],
    page_to_input_image: PointMapping,
) -> list[OctaveLine]:
    """
    Set EncodedSymbol.octave_line on the notes and rests under a line.

    gray is the image given to homr, the space of EncodedSymbol.image_coordinates.
    """
    ordered = sorted(staffs, key=lambda staff: staff.min_y)
    boxes: list[Box] = []
    for staff in ordered:
        x1, y1 = page_to_input_image((staff.min_x, staff.min_y))
        x2, y2 = page_to_input_image((staff.max_x, staff.max_y))
        boxes.append((x1, y1, x2, y2))
    # The box of a grand staff covers both of its staffs, so above and below mean something else.
    lines = [f for f in find_octave_lines(gray, boxes) if not ordered[f.staff].is_grandstaff]
    for voice in voices:
        current: str | None = None
        for symbol in voice:
            if not symbol.rhythm.startswith(("note", "rest")):
                if symbol.rhythm == "newline":
                    current = None
                continue
            if symbol.image_coordinates is not None and symbol.staff is not None:
                current = _line_at(symbol, lines, ordered, boxes)
            symbol.octave_line = current
    return lines


def _line_at(
    symbol: EncodedSymbol, lines: list[OctaveLine], staffs: list[Staff], boxes: list[Box]
) -> str | None:
    if symbol.image_coordinates is None:
        return None
    x = symbol.image_coordinates[0]
    for number, line in enumerate(lines):
        if staffs[line.staff] is not symbol.staff:
            continue
        box = boxes[line.staff]
        tolerance = (box[3] - box[1]) / 4
        if line.x1 - tolerance <= x <= line.x2 + tolerance:
            return f"{number}:{line.shift}"
    return None


def get_octave_shift(line: str) -> int:
    """The shift in a value of EncodedSymbol.octave_line, which is "number:shift"."""
    return int(line.split(":")[1])


def apply_octave_lines(root: ET.Element) -> int:
    """
    Write the marked lines as <octave-shift> and move their notes to the sounding octave, in place.

    Runs after the displayed accidentals, which depend on the printed octave.
    Returns the number of moved notes.
    """
    moved = 0
    for measures in (part.findall("measure") for part in root.iter("part")):
        runs: dict[tuple[str, str], list[tuple[ET.Element, ET.Element]]] = {}
        for measure in measures:
            for note in measure.findall("note"):
                line = note.attrib.pop(OCTAVE_LINE_ATTRIBUTE, None)
                if line is not None:
                    staff = note.findtext("staff") or "1"
                    runs.setdefault((line, staff), []).append((measure, note))
        for (line, staff), run in runs.items():
            pitched = [i for i, (_, note) in enumerate(run) if note.find("pitch") is not None]
            if not pitched:
                continue
            shift = get_octave_shift(line)
            for _, note in run:
                octave = note.find("pitch/octave")
                if octave is not None:
                    octave.text = str(int(octave.text or 0) + shift)
                    moved += 1
            first_measure, first = run[pitched[0]]
            last_measure, last = run[pitched[-1]]
            # Stop first: inserting the start would move the index of the last note.
            last_measure.insert(
                list(last_measure).index(last) + 1, _octave_shift("stop", shift, staff)
            )
            start = "down" if shift > 0 else "up"  # how the notation differs from the sound
            first_measure.insert(
                list(first_measure).index(first), _octave_shift(start, shift, staff)
            )
    return moved


def _octave_shift(kind: str, shift: int, staff: str) -> ET.Element:
    direction = ET.Element("direction", placement="above" if shift > 0 else "below")
    direction_type = ET.SubElement(direction, "direction-type")
    ET.SubElement(direction_type, "octave-shift", type=kind, size="8")
    ET.SubElement(direction, "staff").text = staff
    return direction
