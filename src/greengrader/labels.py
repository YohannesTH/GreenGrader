"""Class names used by the grader.

UNICAMP label numbers are the ones in grains_metadata.tab and in the dataset
description (DOI 10.25824/redu/8BNEOD). Peaberry is a whole sound bean with a
different shape, so the four-class model maps it to normal and keeps the
source name beside the prediction. Immature, sour, shell, and shell-center
beans are not given a four-class label.
"""

from __future__ import annotations

CLASSES: tuple[str, ...] = ("normal", "broken", "black", "insect")

UNICAMP_LABELS: dict[int, str] = {
    1: "sound",
    2: "peaberry",
    3: "black",
    4: "immature",
    5: "sour",
    6: "shell",
    7: "shell_center",
    8: "broken",
    9: "insect",
}

# Source label id -> four-class name. Absent ids are out of scope.
IN_SCOPE: dict[int, str] = {
    1: "normal",
    2: "normal",
    3: "black",
    8: "broken",
    9: "insect",
}

CLASS_TO_INDEX = {name: i for i, name in enumerate(CLASSES)}
