"""Fuzzy rule bases for the FLRS approach and squeeze (fold) reward systems."""

from copy import deepcopy


REFERENCE_APPROACH = {
    "inputs": {
        "alignment_quality": {
            "mfs": {
                "bad": ("left_trapmf", [0.1, 0.35]),
                "good": ("right_trapmf", [0.55, 0.75]),
                "medium": ("trimf", [0.2, 0.45, 0.7]),
            },
            "universe": [0.0, 1.0],
        },
        "closing_speed": {
            "mfs": {
                "away_or_slow": ("left_trapmf", [-1.2, 0.2]),
                "fast": ("right_trapmf", [0.8, 1.4]),
                "moderate": ("trimf", [0.0, 0.4, 1.0]),
            },
            "universe": [-3.0, 3.0],
        },
        "distance": {
            "mfs": {
                "close": ("trimf", [0.4, 1.0, 1.8]),
                "far": ("right_trapmf", [3.2, 4.4]),
                "gate_entry": ("left_trapmf", [0.3, 0.6]),
                "middle": ("trimf", [1.4, 2.8, 4.0]),
            },
            "universe": [0.0, 5.0],
        },
    },
    "output": {
        "mfs": {
            "mild_penalty": ("trimf", [-0.075, -0.045, -0.015]),
            "mild_reward": ("trimf", [0.055, 0.08, 0.105]),
            "neutral": ("trimf", [-0.004, 0.0, 0.004]),
            "strong_penalty": ("left_trapmf", [-0.155, -0.125]),
            "strong_reward": ("right_trapmf", [0.13, 0.15]),
        },
        "num_points": 251,
        "universe": [-0.25, 0.25],
    },
    "rules": [],
}

REFERENCE_SQUEEZE = {
    "inputs": {
        "distance_to_gate_center": {
            "mfs": {
                "near": ("left_trapmf", [0.35, 0.6]),
                "mid": ("trimf", [0.5, 0.8, 1.1]),
                "far": ("right_trapmf", [0.95, 1.3]),
            },
            "universe": [0.0, 2.0],
        },
        "squeeze_amount": {
            "mfs": {
                "open": ("left_trapmf", [0.1, 0.3]),
                "partial": ("trimf", [0.2, 0.5, 0.8]),
                "strong": ("right_trapmf", [0.7, 0.9]),
            },
            "universe": [0.0, 1.0],
        },
        "fit_margin": {
            "mfs": {
                "insufficient": ("left_trapmf", [-0.08, -0.01]),
                "marginal": ("trimf", [-0.03, 0.02, 0.06]),
                "sufficient": ("right_trapmf", [0.03, 0.10]),
            },
            "universe": [-0.15, 0.20],
        },
    },
    "output": {
        "mfs": {
            "strong_penalty": ("left_trapmf", [-1.3, -0.95]),
            "mild_penalty": ("trimf", [-0.75, -0.4, -0.1]),
            "neutral": ("trimf", [-0.05, 0.0, 0.05]),
            "mild_reward": ("trimf", [0.1, 0.4, 0.75]),
            "strong_reward": ("right_trapmf", [0.95, 1.3]),
        },
        "num_points": 251,
        "universe": [-1.5, 1.5],
    },
    "rules": [],
}


def _mf_center(kind, params):
    """Representative crisp value of a membership function (for zero-order Sugeno)."""
    if kind == "trimf":
        return float(params[1])
    if kind == "trapmf":
        return 0.5 * (float(params[1]) + float(params[2]))
    if kind == "left_trapmf":
        return float(params[0])
    if kind == "right_trapmf":
        return float(params[1])
    raise ValueError(f"Unsupported MF type: {kind}")


def to_sugeno(config):
    """Convert a Mamdani rule base to zero-order Sugeno (crisp consequents)."""
    cfg = deepcopy(config)
    labels = list(cfg["output"]["mfs"].keys())
    centers = [
        _mf_center(kind, params) for kind, params in (cfg["output"]["mfs"][lab] for lab in labels)
    ]
    label_to_idx = {lab: i for i, lab in enumerate(labels)}
    cfg["output_values"] = centers
    cfg["rules"] = [
        tuple(rule[:-1]) + (label_to_idx[rule[-1]],)
        for rule in cfg["rules"]
    ]
    # Keep a minimal output block for validation / universe bounds
    cfg["output"] = {
        "universe": cfg["output"]["universe"],
        "num_points": cfg["output"].get("num_points", 101),
        "mfs": {"dummy": ("trimf", [-0.1, 0.0, 0.1])},
    }
    return cfg


def build_flrs_configs(mode: str = "mamdani"):
    """Return (approach_cfg, squeeze_cfg) for the requested inference mode."""
    approach, squeeze = build_reference_configs(True)

    table = {
        "far": {
            "away_or_slow": ("mild_penalty", "mild_penalty", "mild_penalty"),
            "moderate": ("neutral", "mild_reward", "strong_reward"),
            "fast": ("neutral", "mild_reward", "strong_reward"),
        },
        "middle": {
            "away_or_slow": ("mild_penalty", "neutral", "neutral"),
            "moderate": ("neutral", "mild_reward", "strong_reward"),
            "fast": ("mild_penalty", "mild_reward", "strong_reward"),
        },
        "close": {
            "away_or_slow": ("mild_penalty", "neutral", "neutral"),
            "moderate": ("mild_penalty", "mild_reward", "strong_reward"),
            "fast": ("strong_penalty", "neutral", "mild_reward"),
        },
        "gate_entry": {
            "away_or_slow": ("mild_penalty", "neutral", "neutral"),
            "moderate": ("strong_penalty", "mild_reward", "strong_reward"),
            "fast": ("strong_penalty", "mild_penalty", "neutral"),
        },
    }
    approach["rules"] = [
        (f"distance.{d}", f"closing_speed.{v}", f"alignment_quality.{a}", result)
        for d, speeds in table.items()
        for v, results in speeds.items()
        for a, result in zip(("bad", "medium", "good"), results)
    ]

    squeeze_table = {
        ("far", "insufficient"): ("mild_penalty", "mild_penalty", "strong_penalty"),
        ("far", "marginal"): ("neutral", "mild_penalty", "mild_penalty"),
        ("far", "sufficient"): ("mild_reward", "neutral", "mild_penalty"),
        ("mid", "insufficient"): ("mild_penalty", "neutral", "mild_reward"),
        ("mid", "marginal"): ("neutral", "mild_reward", "mild_reward"),
        ("mid", "sufficient"): ("mild_reward", "mild_reward", "neutral"),
        ("near", "insufficient"): ("strong_penalty", "mild_reward", "strong_reward"),
        ("near", "marginal"): ("mild_penalty", "mild_reward", "strong_reward"),
        ("near", "sufficient"): ("strong_reward", "mild_reward", "mild_reward"),
    }
    squeeze["rules"] = [
        (f"distance_to_gate_center.{d}", f"squeeze_amount.{s}", f"fit_margin.{m}", result)
        for (d, m), results in squeeze_table.items()
        for s, result in zip(("open", "partial", "strong"), results)
    ]

    validate(approach)
    validate(squeeze)

    if mode == "sugeno":
        return to_sugeno(approach), to_sugeno(squeeze)
    return approach, squeeze


def build_reference_configs(squeeze_v2: bool = True):
    approach = deepcopy(REFERENCE_APPROACH)
    squeeze = deepcopy(REFERENCE_SQUEEZE)
    if not squeeze_v2:
        squeeze["rules"] = [
            tuple(r[:-1])
            + (
                "strong_reward"
                if r[0] == "distance_to_gate_center.far" and r[1] == "squeeze_amount.open"
                else "mild_reward"
                if r[0] == "distance_to_gate_center.far" and r[1] == "squeeze_amount.partial"
                else r[-1],
            )
            for r in squeeze["rules"]
        ]
    return approach, squeeze


def validate(config):
    expected = 1
    for spec in config["inputs"].values():
        expected *= len(spec["mfs"])
    seen = set()
    for rule in config["rules"]:
        if len(rule) != len(config["inputs"]) + 1:
            raise ValueError(f"Invalid rule arity: {rule}")
        for antecedent in rule[:-1]:
            name, label = antecedent.split(".", 1)
            if name not in config["inputs"] or label not in config["inputs"][name]["mfs"]:
                raise ValueError(f"Unknown antecedent: {antecedent}")
        if rule[-1] not in config["output"]["mfs"]:
            raise ValueError(f"Unknown consequent: {rule[-1]}")
        key = tuple(sorted(rule[:-1]))
        if key in seen:
            raise ValueError(f"Duplicate rule: {rule}")
        seen.add(key)
    if len(seen) != expected:
        raise ValueError(f"Incomplete rule table: {len(seen)} / {expected}")
