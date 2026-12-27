"""Indicative defect screen from the October 2010 ECX coffee contracts.

The point rows below are the washed-commercial and unwashed-commercial defect
columns in that document (primary defect by count, secondary defect by weight
share). They are not a current official grade. Cup, odor, color, shape, moisture,
and screen size are not visible as measurements in a photograph, and the 2010
pages checked for this project do not state a sample mass next to the count.
"""

from __future__ import annotations

WASHED_PRIMARY_POINTS = (
    (0, 0, 10),
    (1, 4, 8),
    (5, 6, 6),
    (7, 10, 4),
    (11, 15, 2),
    (16, 10**9, 1),
)

# Upper bounds are exclusive except the open top bin. The published rows are
# <5, <8, <10, <12, <14, and above 14.
WASHED_SECONDARY_PERCENT = (
    (5.0, 10),
    (8.0, 8),
    (10.0, 6),
    (12.0, 4),
    (14.0, 2),
    (10**9, 1),
)

# The October 2010 table prints "<5" then "6-10". A count of exactly 5 is not
# named, so it takes the 6-10 points rather than the top bin.
UNWASHED_PRIMARY_POINTS = (
    (0, 4, 15),
    (5, 10, 12),
    (11, 15, 9),
    (16, 20, 6),
    (21, 25, 3),
    (26, 10**9, 1.5),
)

UNWASHED_SECONDARY_PERCENT = (
    (5.0, 15),
    (10.0, 12),
    (15.0, 9),
    (20.0, 6),
    (25.0, 3),
    (10**9, 1.5),
)


def _points_for_count(count: int, table: tuple[tuple[int, int, float], ...]) -> float:
    for low, high, points in table:
        if low <= count <= high:
            return float(points)
    return float(table[-1][2])


def _points_for_percent(percent: float, table: tuple[tuple[float, float], ...]) -> float:
    for limit, points in table:
        if percent < limit:
            return float(points)
    return float(table[-1][1])


def indicative_screen(
    counts: dict[str, int],
    areas: dict[str, float],
    *,
    process: str = "washed",
    treat_as_graded_sample: bool = False,
) -> dict:
    """Turn visible counts into a dated, partial defect screen.

    Black and insect are both counted as primary because the four-class model
    has no slight-versus-severe insect split. The October 2010 definition lists
    full insect damage as primary and slight insect damage as secondary, so
    this count is biased high whenever the model calls a slight injury "insect".
    Broken area is the secondary weight share. Partial black is not separated
    from full black.
    """
    black = int(counts.get("black", 0))
    insect = int(counts.get("insect", 0))
    broken = int(counts.get("broken", 0))
    normal = int(counts.get("normal", 0))
    primary_count = black + insect
    total_area = sum(float(areas.get(name, 0.0)) for name in ("normal", "broken", "black", "insect"))
    broken_area = float(areas.get("broken", 0.0))
    secondary_percent = (100.0 * broken_area / total_area) if total_area else None
    process = process if process in {"washed", "unwashed"} else "washed"
    points = None
    if treat_as_graded_sample and secondary_percent is not None:
        if process == "washed":
            points = {
                "primary_defect_points": _points_for_count(primary_count, WASHED_PRIMARY_POINTS),
                "secondary_defect_points": _points_for_percent(secondary_percent, WASHED_SECONDARY_PERCENT),
                "table": "ECX coffee contracts, October 2010, washed commercial defect columns",
            }
        else:
            points = {
                "primary_defect_points": _points_for_count(primary_count, UNWASHED_PRIMARY_POINTS),
                "secondary_defect_points": _points_for_percent(secondary_percent, UNWASHED_SECONDARY_PERCENT),
                "table": "ECX coffee contracts, October 2010, unwashed commercial defect columns",
            }
    return {
        "official_grade": None,
        "is_official_ecx_grade": False,
        "process": process,
        "treat_as_graded_sample": treat_as_graded_sample,
        "visible_counts": {
            "normal": normal,
            "broken": broken,
            "black": black,
            "insect": insect,
            "primary_black_plus_insect": primary_count,
        },
        "broken_weight_percent_in_photo": secondary_percent,
        "partial_defect_points": points,
        "not_measured": [
            "moisture",
            "screen size",
            "odor",
            "color points",
            "shape and make",
            "cup cleanness",
            "acidity",
            "body",
            "flavor",
        ],
        "assumptions": [
            "Insect predictions are counted as full (primary) insect damage. Slight insect damage is secondary in the 2010 list, and this model cannot tell them apart.",
            "Black predictions are counted as full black. Partial black is secondary in the 2010 list.",
            "Broken weight share uses segmented pixel area inside this photo, not a scale.",
            "Point lookup runs only when the caller asserts that this photo is the grading sample. The 2010 pages used here do not state that sample's mass.",
        ],
    }
