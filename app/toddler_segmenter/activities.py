"""The study's activity codes and how reference labels are assigned to the four groups.

The 23 observed activities (plus "falling", which the study left out) and their groups follow
the paper's coding scheme (``configs/labels.yaml`` for the codes, ``scripts/57_prepare_four_group_data.py``
for the four groups). Reference labels may be given as these activity names (common spellings
are recognized), as the study's activity codes 0-23, as the group names, or as group codes 0-3.
"""

from __future__ import annotations

import re

from .groups import GROUPS

# Study activity codes (configs/labels.yaml) -> (activity, group); None = left out of the comparison.
ACTIVITIES: dict[int, tuple[str, str | None]] = {
    0: ("carried by adult", "CARRIED"),
    1: ("climb down", "MVPA"),
    2: ("climb up", "MVPA"),
    3: ("crawl", "MVPA"),
    4: ("falling", None),  # a point event; excluded in the study
    5: ("held by adult", "SED"),
    6: ("jumping", "MVPA"),
    7: ("kneeling", "LPA"),
    8: ("lie down", "SED"),
    9: ("picked up", "CARRIED"),
    10: ("pushed on toy", "SED"),
    11: ("ride a ride-on toy", "MVPA"),
    12: ("roll around", "MVPA"),
    13: ("run", "MVPA"),
    14: ("set down", "CARRIED"),
    15: ("sit down (stand to sit)", "LPA"),
    16: ("sitting", "SED"),
    17: ("slide down a surface", "MVPA"),
    18: ("slide down slide", "MVPA"),
    19: ("squatting", "LPA"),
    20: ("stand up (sit to stand)", "LPA"),
    21: ("standing", "LPA"),
    22: ("supported walking", "MVPA"),
    23: ("walk", "MVPA"),
}

# Other spellings of the activity names (after normalize()).
_ACTIVITY_ALIASES = {
    "carried by adult": ["carried", "carried by an adult", "being carried", "carry", "carried by caregiver"],
    "climb down": ["climbing down", "climbs down"],
    "climb up": ["climbing up", "climbs up"],
    "crawl": ["crawling", "crawls"],
    "falling": ["fall", "falls", "fell"],
    "held by adult": ["held", "held by an adult", "held by caregiver", "being held"],
    "jumping": ["jump", "jumps"],
    "kneeling": ["kneel", "kneels"],
    "lie down": ["lying", "lying down", "lie", "lies down", "laying", "laying down"],
    "picked up": ["pick up", "picking up", "picked up by adult", "lifted"],
    "pushed on toy": ["pushed on a toy", "pushed on ride on toy", "pushed on a ride on toy"],
    "ride a ride-on toy": ["ride on toy", "riding a ride on toy", "riding ride on toy", "ride a ride on toy",
                           "riding"],
    "roll around": ["rolling", "rolling around", "roll", "rolls"],
    "run": ["running", "runs"],
    "set down": ["setting down", "put down", "set down by adult"],
    "sit down (stand to sit)": ["sit down", "stand to sit", "sitting down", "sit down stand to sit"],
    "sitting": ["sit", "sits", "seated"],
    "slide down a surface": ["slide down surface", "sliding down a surface", "sliding down surface"],
    "slide down slide": ["slide down a slide", "sliding down slide", "sliding down a slide", "slide", "sliding"],
    "squatting": ["squat", "squats"],
    "stand up (sit to stand)": ["stand up", "sit to stand", "standing up", "stand up sit to stand"],
    "standing": ["stand", "stands"],
    "supported walking": ["supported walk", "walking with support", "assisted walking"],
    "walk": ["walking", "walks"],
}

_GROUP_ALIASES = {
    "CARRIED": ["carried", "nvm", "non volitional movement"],
    "SED": ["sed", "sedentary", "sedentary behavior", "sedentary behaviour"],
    "LPA": ["lpa", "light", "light activity", "light physical activity"],
    "MVPA": ["mvpa", "moderate to vigorous", "moderate to vigorous activity",
             "moderate to vigorous physical activity", "mvpa activity"],
}

# Values that mean "no label here"; such timestamps are not compared.
_MISSING = {"", "nan", "none", "null", "na", "n a", "unknown", "unlabeled", "unlabelled", "not labeled",
            "not labelled", "out of view", "not visible", "off camera", "missing"}
_MISSING_NUMBERS = {-1, -99, -999}


def normalize(value: object) -> str:
    """Lower case, punctuation as spaces, single spaces (e.g. 'Sit-to-stand' -> 'sit to stand')."""
    return " ".join(re.sub(r"[^a-z0-9]+", " ", str(value).lower()).split())


def _vocabulary() -> dict[str, tuple[str, str | None]]:
    words: dict[str, tuple[str, str | None]] = {}
    for _, (name, group) in ACTIVITIES.items():
        for spelling in [name, *_ACTIVITY_ALIASES.get(name, [])]:
            words[normalize(spelling)] = (name, group)
    for group, spellings in _GROUP_ALIASES.items():
        for spelling in [group, *spellings]:
            words.setdefault(normalize(spelling), (f"group {group}", group))
    return words


VOCABULARY = _vocabulary()
STATUS_COMPARED = "compared"
STATUS_EXCLUDED = "left out (as in the study)"
STATUS_MISSING = "no label"
STATUS_UNKNOWN = "not recognized"
NOT_COMPARED = "(not compared)"

NUMERIC_ACTIVITY = "study activity codes 0–23"
NUMERIC_GROUP = "group codes 0–3 (CARRIED, SED, LPA, MVPA)"


def clean(value: object) -> str | None:
    """A raw label as text (integers without '.0'); None for empty cells."""
    if value is None:
        return None
    if isinstance(value, float):
        if value != value:  # NaN
            return None
        if value.is_integer():
            return str(int(value))
    text = str(value).strip()
    if text.endswith(".0") and text[:-2].lstrip("-").isdigit():
        text = text[:-2]
    return text if text and text.lower() != "nan" else None


def _as_int(text: str) -> int | None:
    return int(text) if re.fullmatch(r"-?\d+", text) else None


def is_numeric(values) -> bool:
    present = [v for v in values if v is not None]
    return bool(present) and all(_as_int(v) is not None for v in present)


def default_numeric_scheme(values) -> str:
    """Numeric labels: study activity codes when any code is above 3, otherwise group codes."""
    numbers = [_as_int(v) for v in values if v is not None and _as_int(v) is not None]
    return NUMERIC_ACTIVITY if any(n > 3 for n in numbers) else NUMERIC_GROUP


def interpret(value: str | None, numeric_scheme: str = NUMERIC_ACTIVITY) -> tuple[str, str | None, str]:
    """(meaning, group, status) of one raw label."""
    if value is None:
        return "empty", None, STATUS_MISSING
    number = _as_int(value)
    if number is not None:
        if number in _MISSING_NUMBERS:
            return "missing-label code", None, STATUS_MISSING
        if numeric_scheme == NUMERIC_GROUP:
            if 0 <= number < len(GROUPS):
                return f"group {GROUPS[number]}", GROUPS[number], STATUS_COMPARED
            return "not a group code", None, STATUS_UNKNOWN
        if number in ACTIVITIES:
            name, group = ACTIVITIES[number]
            return name, group, STATUS_COMPARED if group else STATUS_EXCLUDED
        return "not an activity code", None, STATUS_UNKNOWN
    key = normalize(value)
    if key in VOCABULARY:
        name, group = VOCABULARY[key]
        return name, group, STATUS_COMPARED if group else STATUS_EXCLUDED
    if key in _MISSING:
        return "no label", None, STATUS_MISSING
    return "not recognized", None, STATUS_UNKNOWN


def recognized_share(values, counts=None) -> float:
    """Share of labelled entries (weighted by counts) whose label is recognized."""
    values = list(values)
    counts = list(counts) if counts is not None else [1] * len(values)
    scheme = default_numeric_scheme(values) if is_numeric(values) else NUMERIC_ACTIVITY
    known = total = 0
    for value, count in zip(values, counts):
        status = interpret(value, scheme)[2]
        if status == STATUS_MISSING:
            continue
        total += count
        known += count if status != STATUS_UNKNOWN else 0
    return known / total if total else 0.0


def default_mapping(values, numeric_scheme: str) -> dict[str, str | None]:
    """Raw label -> group (None: not compared)."""
    return {v: interpret(v, numeric_scheme)[1] for v in values if v is not None}
