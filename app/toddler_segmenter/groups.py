"""The four activity groups of the paper, with the colors and wording used by the tool."""

from __future__ import annotations

GROUPS = ["CARRIED", "SED", "LPA", "MVPA"]

# Colorblind-safe for every pair of groups (checked with the deuteranopia, protanopia and
# tritanopia simulations of the dataviz palette validator); hues follow the paper's figures
# (purple, blue, amber, red). Group names are always shown next to the colors.
COLORS = {
    "CARRIED": "#8e44c9",
    "SED": "#22a0c8",
    "LPA": "#f2a600",
    "MVPA": "#e0453a",
}
NOT_CLASSIFIED = "Not classified"
NOT_CLASSIFIED_COLOR = "#d9d9d9"

LABELS = {
    "CARRIED": "Carried by an adult",
    "SED": "Sedentary",
    "LPA": "Light activity",
    "MVPA": "Moderate-to-vigorous activity",
}

DEFINITIONS = {
    "CARRIED": "Transport, lifting and lowering by an adult; the movement is produced by the caregiver.",
    "SED": "Seated or lying postures with little movement, including stationary holding and passive seated toy travel.",
    "LPA": "Upright postures and postural transitions that need active postural control, without locomotion.",
    "MVPA": "Child-produced locomotion or dynamic whole-body activity.",
}

EXAMPLES = {
    "CARRIED": "carried by adult, picked up, set down",
    "SED": "sitting, lying down, held by adult (not moving), pushed on toy",
    "LPA": "standing, kneeling, squatting, sit-to-stand, stand-to-sit",
    "MVPA": "walking, supported walking, crawling, climbing, running, jumping, rolling, riding a ride-on toy, sliding",
}
