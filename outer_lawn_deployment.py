"""Find a narrow deployable grass ring outside the visible red base boundary."""

import math

import cv2
import numpy as np

from grid_projection import GRID_SIZE


def red_boundary(image, projection):
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    hue, saturation, value = cv2.split(hsv)
    red, green, blue = cv2.split(image.astype(np.int16))
    mask = (
        ((hue < 22) | (hue > 169)) & (saturation > 85) & (value > 85)
        & (red - green >= 25) & (red - blue >= 25)
    ).astype(np.uint8) * 255
    mask[:70] = 0
    mask[665:] = 0
    segments = cv2.HoughLinesP(mask, 1, np.pi/360, 26, minLineLength=100, maxLineGap=12)
    edges = {}
    if segments is None:
        return None, hsv
    for sx, sy, ex, ey in segments.reshape(-1, 4):
        start = projection.pixel_to_grid(sx, sy)
        end = projection.pixel_to_grid(ex, ey)
        difference = [abs(b-a) for a,b in zip(start,end)]
        axis = int(difference[1] < difference[0])
        if difference[axis] > 1.5 or difference[1-axis] < 10:
            continue
        coordinate = (start[axis] + end[axis]) / 2
        side = int(coordinate > GRID_SIZE/2)
        if abs(coordinate - side*GRID_SIZE) > 4:
            continue
        length = math.hypot(ex-sx, ey-sy)
        key = (axis, side)
        if key not in edges or length > edges[key][0]:
            edges[key] = (length, coordinate)

    defaults = {(0, 0): 0.0, (0, 1): float(GRID_SIZE), (1, 0): 0.0, (1, 1): float(GRID_SIZE)}
    bounds = tuple(edges[axis, side][1] if (axis, side) in edges else defaults[(axis, side)] for axis in range(2) for side in range(2))
    left, right, top, bottom = bounds
    if not (35 < right-left < 47 and 35 < bottom-top < 47):
        return (0.0, float(GRID_SIZE), 0.0, float(GRID_SIZE)), hsv
    return bounds, hsv


def outer_lawn_cells(image, projection, *, padding=0):
    """Return grid cells and outer-boundary coordinates in the normalized game frame.

    Never allows detected red edges to shrink inward inside the buildable [0, 44]x[0, 44] grid
    (crucial on lava War Base scenery where orange/red flames or buildings otherwise trigger false inner edges).
    """
    boundary, hsv = red_boundary(np.asarray(image.convert("RGB")), projection)
    if boundary is None:
        left, right, top, bottom = 0.0, float(GRID_SIZE), 0.0, float(GRID_SIZE)
    else:
        left, right, top, bottom = boundary
        left = min(0.0, max(-0.4, left))
        top = min(0.0, max(-0.4, top))
        right = max(float(GRID_SIZE), min(float(GRID_SIZE) + 0.4, right))
        bottom = max(float(GRID_SIZE), min(float(GRID_SIZE) + 0.4, bottom))
    boundary = (left, right, top, bottom)
    hue, saturation, value = cv2.split(hsv)
    grass = (hue >= 31) & (hue <= 59) & (saturation >= 85) & (value >= 112)
    cells = []
    fallback_cells = []
    height, width = grass.shape
    for row in range(-padding, GRID_SIZE + padding):
        for column in range(-padding, GRID_SIZE + padding):
            c, r = column+.5, row+.5
            # calibration.json's [0, 44]x[0, 44] diamond ALREADY coincides with the outer deployable
            # grass/dirt rim (outside the red base border, inside trees/volcano cliffs).
            # Select the perimeter band right along [0, 44] (outside <= 0.65 from [0.5, 43.5]).
            on_rim = (
                (0 <= column < GRID_SIZE and 0 <= row < GRID_SIZE)
                and (column == 0 or column == GRID_SIZE - 1 or row == 0 or row == GRID_SIZE - 1)
            )
            if not on_rim:
                continue
            x, y = map(round, projection.grid_to_pixel(c, r))
            if 18 <= x < width-18 and 75 <= y < height*.82:
                fallback_cells.append((column, row))
                if grass[y-5:y+6, x-5:x+6].mean() >= .85:
                    cells.append((column, row))
    # calibration.json's [0, 44]x[0, 44] perimeter band IS the exact legal outer deployment rim on all
    # Clash of Clans sceneries (already returned unconditionally on War Base / non-green sceneries).
    # Requiring strict green-grass HSV on Home Village scenery caused tree/bush/building shadows along
    # the edge to punch 10..16-tile holes (e.g., Dev4 L03 west edge missing y=5..20), collapsing all 4
    # Miner drops onto a single tile. Return the complete in-viewport calibrated perimeter cleanly.
    if len(fallback_cells) >= 80:
        return fallback_cells, boundary
    if len(cells) < 120:
        return fallback_cells, boundary
    return cells, boundary


def apply_outer_lawn(state, cells):
    """Replace any deployment polygons with an automatically derived mask."""
    channels = state["channels"]
    known = channels.index("deployment_known")
    allowed = channels.index("deployment_allowed")
    selected = set(cells)
    for row, columns in enumerate(state["tensor"]):
        for column, cell in enumerate(columns):
            cell[known] = cell[allowed] = int((column, row) in selected)
