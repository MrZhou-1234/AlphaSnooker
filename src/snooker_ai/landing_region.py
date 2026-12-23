"""Validated union of table-space shapes and a row-major brush mask."""

from __future__ import annotations

import base64
import binascii
import math


BRUSH_ROWS = 384
MAX_SHAPES = 64
BOUNDARY_TOLERANCE = 1e-8


def _number(value):
    if type(value) not in (int, float):
        raise ValueError("期望区域坐标必须是有限数值")
    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError("期望区域坐标必须是有限数值") from error
    if not math.isfinite(number):
        raise ValueError("期望区域坐标必须是有限数值")
    return number


def checked_region(raw, table):
    if raw is None:
        return None, b""
    if not isinstance(raw, dict) or not isinstance(shapes := raw.get("shapes"), list):
        raise ValueError("期望区域格式无效")
    if len(shapes) > MAX_SHAPES:
        raise ValueError(f"单杆最多可以记录 {MAX_SHAPES} 个期望区域图形")
    checked = []
    for item in shapes:
        if not isinstance(item, dict):
            raise ValueError("期望区域图形格式无效")
        kind = item.get("kind")
        x, y = _number(item.get("x")), _number(item.get("y"))
        if kind == "rectangle":
            width, height = _number(item.get("width")), _number(item.get("height"))
            if min(width, height) <= 0:
                raise ValueError("矩形宽高必须大于零")
            edges = (x, y, x + width, y + height)
            shape = dict(kind=kind, x=x, y=y, width=width, height=height)
        elif kind == "circle":
            radius = _number(item.get("radius"))
            if radius <= 0:
                raise ValueError("圆形半径必须大于零")
            edges = (x - radius, y - radius, x + radius, y + radius)
            shape = dict(kind=kind, x=x, y=y, radius=radius)
        else:
            raise ValueError("期望区域仅支持矩形和圆形")
        eps = BOUNDARY_TOLERANCE
        if min(edges[:2]) < -eps or edges[2] > table.width + eps or edges[3] > table.length + eps:
            raise ValueError("期望区域必须在球桌范围内")
        checked.append(shape)

    brush = raw.get("brush")
    mask = b""
    if brush is not None:
        columns = max(1, min(BRUSH_ROWS, math.ceil(table.width / table.length * BRUSH_ROWS)))
        if (not isinstance(brush, dict) or type(brush.get("columns")) is not int
                or type(brush.get("rows")) is not int or brush["columns"] != columns
                or brush["rows"] != BRUSH_ROWS or not isinstance(brush.get("mask"), str)):
            raise ValueError("期望区域涂抹图层尺寸无效")
        cells = columns * BRUSH_ROWS
        size = (cells + 7) // 8
        try:
            mask = base64.b64decode(brush["mask"], validate=True)
        except (ValueError, binascii.Error) as error:
            raise ValueError("期望区域涂抹数据无效") from error
        if len(mask) != size or (cells % 8 and mask[-1] >> (cells % 8)):
            raise ValueError("期望区域涂抹图层长度无效")
        brush = (dict(columns=columns, rows=BRUSH_ROWS, mask=base64.b64encode(mask).decode("ascii"))
                 if any(mask) else None)

    if not checked and brush is None:
        return None, b""
    return dict(shapes=checked, brush=brush), mask


def region_contains(region, mask, point, table):
    if region is None:
        return None
    if point is None:
        return False
    x, y = point[:2]
    if not (0 <= x <= table.width and 0 <= y <= table.length):
        return False
    for shape in region["shapes"]:
        sx, sy = shape["x"], shape["y"]
        if shape["kind"] == "rectangle":
            if sx <= x <= sx + shape["width"] and sy <= y <= sy + shape["height"]:
                return True
        elif math.hypot(x - sx, y - sy) <= shape["radius"]:
            return True
    if brush := region["brush"]:
        col = min(brush["columns"] - 1, int(x / table.width * brush["columns"]))
        row = min(brush["rows"] - 1, int(y / table.length * brush["rows"]))
        cell = row * brush["columns"] + col
        return bool(mask[cell // 8] & (1 << (cell % 8)))
    return False
