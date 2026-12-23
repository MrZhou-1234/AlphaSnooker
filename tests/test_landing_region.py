import base64
import math

import pytest

from snooker_ai.landing_region import BRUSH_ROWS, checked_region, region_contains
from snooker_ai.model import TableConfig


TABLE = TableConfig()


def test_shape_and_brush_union_includes_boundaries_and_ignores_empty_layers():
    columns = math.ceil(TABLE.width / TABLE.length * BRUSH_ROWS)
    mask = bytearray((columns * BRUSH_ROWS + 7) // 8)
    cell = columns * BRUSH_ROWS - 1
    mask[cell // 8] |= 1 << (cell % 8)
    rectangle = {"kind": "rectangle", "x": 0, "y": 0, "width": .3, "height": .4}
    circle = {"kind": "circle", "x": 1., "y": 1., "radius": .1}
    brush = {"columns": columns, "rows": BRUSH_ROWS, "mask": base64.b64encode(mask).decode()}
    region, ink = checked_region({"shapes": [rectangle, circle], "brush": brush}, TABLE)
    assert region_contains(region, ink, (.3, .4), TABLE)
    assert region_contains(region, ink, (1.06, 1.06), TABLE)
    assert region_contains(region, ink, (TABLE.width, TABLE.length), TABLE)
    assert not region_contains(region, ink, (.5, .5), TABLE)
    assert not region_contains(region, ink, None, TABLE)
    assert not region_contains(region, ink, (-.01, .2), TABLE)
    assert checked_region({"shapes": [], "brush": None}, TABLE) == (None, b"")


@pytest.mark.parametrize("shape", [
    {"kind": "rectangle", "x": -.01, "y": 0, "width": .3, "height": .4},
    {"kind": "circle", "x": .01, "y": 1., "radius": .1},
    {"kind": "circle", "x": .5, "y": 1., "radius": float("nan")},
])
def test_invalid_shapes_are_rejected(shape):
    with pytest.raises(ValueError):
        checked_region({"shapes": [shape]}, TABLE)


def test_malformed_brush_cannot_be_interpreted_as_region():
    with pytest.raises(ValueError):
        checked_region({"shapes": [], "brush": {"columns": 1, "rows": 1, "mask": "!!"}}, TABLE)
