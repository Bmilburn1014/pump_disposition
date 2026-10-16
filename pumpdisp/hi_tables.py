"""ANSI/HI 14.6 / ISO 9906 lookup tables used for point QA and guarantee checks.

Amplitude of fluctuation is interpreted as (max-min)/2 relative to the mean,
i.e. half of peak-to-peak, matching the usual reading of 'amplitude' in those
tables. Peak-to-peak percent is also stored so an engineer can apply shop rules.
"""

from __future__ import annotations

# Table 14.6.3.3.2 / ISO 9906 Table 3 — permissible amplitude of fluctuation
# as a percentage of the mean value.
FLUCTUATION_PCT = {
    1: {
        "flow": 2.0,
        "diff_head": 3.0,
        "discharge_head": 2.0,
        "suction_head": 2.0,
        "power": 2.0,
        "speed": 0.5,
        "torque": 2.0,
    },
    2: {
        "flow": 3.0,
        "diff_head": 4.0,
        "discharge_head": 3.0,
        "suction_head": 3.0,
        "power": 3.0,
        "speed": 1.0,
        "torque": 3.0,
    },
    3: {
        "flow": 6.0,
        "diff_head": 10.0,
        "discharge_head": 6.0,
        "suction_head": 6.0,
        "power": 6.0,
        "speed": 2.0,
        "torque": 6.0,
    },
}

# ISO 9906 Table 8 / HI 14.6.3.4 — guarantee-point tolerances (% of guaranteed)
# Unilateral grades have 0 on the unfavorable side.
ACCEPTANCE_TOLERANCE = {
    "1B": {"Q": (-5.0, 5.0), "H": (-3.0, 3.0), "P": (None, 4.0), "eta": (-3.0, None)},
    "1E": {"Q": (-5.0, 5.0), "H": (-3.0, 3.0), "P": (None, 4.0), "eta": (0.0, None)},
    "1U": {"Q": (0.0, 10.0), "H": (0.0, 6.0), "P": (None, 10.0), "eta": (0.0, None)},
    "2B": {"Q": (-8.0, 8.0), "H": (-5.0, 5.0), "P": (None, 8.0), "eta": (-5.0, None)},
    "2U": {"Q": (0.0, 16.0), "H": (0.0, 10.0), "P": (None, 16.0), "eta": (-5.0, None)},
    "3B": {"Q": (-9.0, 9.0), "H": (-7.0, 7.0), "P": (None, 9.0), "eta": (-7.0, None)},
}

GRADE_TO_FLUCTUATION_FAMILY = {
    "1B": 1,
    "1E": 1,
    "1U": 1,
    "2B": 2,
    "2U": 2,
    "3B": 3,
}

CHANNEL_TO_FLUCTUATION_KEY = {
    "flow": "flow",
    "suction_pressure": "suction_head",
    "discharge_pressure": "discharge_head",
    "speed": "speed",
    "power": "power",
    "torque": "torque",
    "temperature": None,  # ISO uses 0.3 C absolute, handled separately
}


def fluctuation_limit_pct(grade: str, channel: str) -> float | None:
    family = GRADE_TO_FLUCTUATION_FAMILY.get(str(grade).upper(), 2)
    key = CHANNEL_TO_FLUCTUATION_KEY.get(channel)
    if key is None:
        return None
    return FLUCTUATION_PCT[family][key]
