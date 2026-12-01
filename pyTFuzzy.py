"""Validated fuzzy inference; min AND, max Mamdani aggregation, sampled centroid."""

import math
from copy import deepcopy
from numbers import Real

import torch


class GeneralFuzzyTorch:
    _MF_ARITY = {"trimf": 3, "trapmf": 4, "left_trapmf": 2, "right_trapmf": 2}

    def __init__(
        self,
        config,
        mode="sugeno",
        device="cuda",
        default_output=0.0,
        check_finite_inputs=False,
    ):
        if mode not in ("mamdani", "sugeno"):
            raise ValueError("mode must be 'mamdani' or 'sugeno'")
        self.config = deepcopy(config)
        self.mode = mode
        self.device = torch.device(device)
        self.default_output = self._number(default_output, "default_output")
        self.check_finite_inputs = bool(check_finite_inputs)
        if self.mode == "sugeno" and isinstance(self.config, dict):
            self.config.setdefault("output_values", [])
        self._validate_config()
        low, high = self.config["output"]["universe"]
        self.output_universe = torch.linspace(
            float(low),
            float(high),
            int(self.config["output"].get("num_points", 1001)),
            device=self.device,
            dtype=torch.float32,
        )
        self._cached_output_mf_values = self._build_output_mf_cache()

    @staticmethod
    def _number(value, name):
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
            raise ValueError(f"{name} must be a finite real number; got {value!r}")
        return float(value)

    def _validate_universe(self, universe, name):
        if not isinstance(universe, (tuple, list)) or len(universe) != 2:
            raise ValueError(f"{name} must be [low, high]")
        low, high = [self._number(v, name) for v in universe]
        if low >= high:
            raise ValueError(f"{name} requires low < high")

    def _validate_mfs(self, mfs, name):
        if not isinstance(mfs, dict) or not mfs:
            raise ValueError(f"{name} must be a non-empty dictionary")
        for label, spec in mfs.items():
            if not isinstance(label, str) or not label:
                raise ValueError(f"Invalid membership label in {name}: {label!r}")
            if not isinstance(spec, (tuple, list)) or len(spec) != 2:
                raise ValueError(f"{name}.{label} must be (type, parameters)")
            mf_type, params = spec
            if mf_type not in self._MF_ARITY:
                raise ValueError(f"Unsupported membership type: {mf_type!r}")
            if not isinstance(params, (tuple, list)) or len(params) != self._MF_ARITY[mf_type]:
                raise ValueError(f"Wrong parameter count for {name}.{label}")
            p = [self._number(v, f"{name}.{label}") for v in params]
            if mf_type == "trapmf":
                valid = p[0] < p[1] <= p[2] < p[3]
            else:
                valid = all(a < b for a, b in zip(p, p[1:]))
            if not valid:
                raise ValueError(f"Invalid endpoint ordering for {name}.{label}: {params}")

    def _validate_config(self):
        if not isinstance(self.config, dict):
            raise TypeError("config must be a dictionary")
        inputs = self.config.get("inputs")
        if not isinstance(inputs, dict) or not inputs:
            raise ValueError("config['inputs'] must be non-empty")
        for name, spec in inputs.items():
            if not isinstance(name, str) or not name or "." in name:
                raise ValueError(f"Invalid input name: {name!r}")
            if not isinstance(spec, dict):
                raise ValueError(f"Input {name} must be a dictionary")
            self._validate_universe(spec.get("universe"), f"inputs.{name}.universe")
            self._validate_mfs(spec.get("mfs"), f"inputs.{name}.mfs")
        output = self.config.get("output")
        if not isinstance(output, dict):
            raise ValueError("config['output'] must be a dictionary")
        self._validate_universe(output.get("universe"), "output.universe")
        points = output.get("num_points", 1001)
        if isinstance(points, bool) or not isinstance(points, int) or points < 2:
            raise ValueError("output.num_points must be an integer >= 2")
        if self.mode == "mamdani":
            self._validate_mfs(output.get("mfs"), "output.mfs")
        values = self.config.get("output_values", [])
        if self.mode == "sugeno":
            if not isinstance(values, (tuple, list)):
                raise ValueError("output_values must be a list or tuple")
            for value in values:
                self._number(value, "output_values entry")
        rules = self.config.get("rules")
        if not isinstance(rules, (tuple, list)) or not rules:
            raise ValueError("config['rules'] must be non-empty")
        for i, rule in enumerate(rules):
            if not isinstance(rule, (tuple, list)) or len(rule) < 2:
                raise ValueError(f"Invalid rule {i}: {rule!r}")
            *antecedents, consequent = rule
            for antecedent in antecedents:
                if not isinstance(antecedent, str) or "." not in antecedent:
                    raise ValueError(f"Invalid antecedent in rule {i}: {antecedent!r}")
                name, label = antecedent.split(".", 1)
                if name not in inputs or label not in inputs[name]["mfs"]:
                    raise ValueError(f"Unknown antecedent in rule {i}: {antecedent}")
            if self.mode == "mamdani":
                if not isinstance(consequent, str) or consequent not in output["mfs"]:
                    raise ValueError(f"Invalid Mamdani consequent in rule {i}: {consequent!r}")
            elif isinstance(consequent, bool):
                raise TypeError(f"Boolean Sugeno consequent in rule {i}")
            elif isinstance(consequent, int):
                if not 0 <= consequent < len(values):
                    raise IndexError(f"Sugeno consequent index out of range in rule {i}")
            elif isinstance(consequent, dict):
                for key, coef in consequent.items():
                    if key != "bias" and key not in inputs:
                        raise ValueError(f"Unknown Sugeno coefficient variable: {key}")
                    self._number(coef, f"rule {i} coefficient {key}")
            else:
                raise TypeError(f"Invalid Sugeno consequent in rule {i}: {consequent!r}")

    @staticmethod
    def trimf(x, abc):
        a, b, c = abc
        eps = torch.finfo(x.dtype).eps
        return torch.minimum((x - a) / max(b - a, eps), (c - x) / max(c - b, eps)).clamp(0.0, 1.0)

    @staticmethod
    def trapmf(x, abcd):
        a, b, c, d = abcd
        eps = torch.finfo(x.dtype).eps
        return torch.minimum(
            torch.minimum((x - a) / max(b - a, eps), torch.ones_like(x)),
            (d - x) / max(d - c, eps),
        ).clamp(0.0, 1.0)

    @staticmethod
    def left_trapmf(x, cd):
        c, d = cd
        eps = torch.finfo(x.dtype).eps
        falling = (d - x) / max(d - c, eps)
        return torch.where(
            x <= c,
            torch.ones_like(x),
            torch.where(x >= d, torch.zeros_like(x), falling),
        ).clamp(0.0, 1.0)

    @staticmethod
    def right_trapmf(x, ab):
        a, b = ab
        eps = torch.finfo(x.dtype).eps
        rising = (x - a) / max(b - a, eps)
        return torch.where(
            x <= a,
            torch.zeros_like(x),
            torch.where(x >= b, torch.ones_like(x), rising),
        ).clamp(0.0, 1.0)

    def _build_output_mf_cache(self):
        if self.mode != "mamdani":
            return None
        return {
            name: getattr(self, kind)(self.output_universe, params)
            for name, (kind, params) in self.config["output"]["mfs"].items()
        }

    def fuzzify_inputs(self, inputs):
        fuzzified, raw_inputs = {}, {}
        batch_size = None
        for name, spec in self.config["inputs"].items():
            if name not in inputs:
                raise KeyError(f"Missing fuzzy input '{name}'; available: {list(inputs)}")
            value = inputs[name]
            if not torch.is_tensor(value):
                raise TypeError(f"Fuzzy input '{name}' must be a torch.Tensor")
            x = value.reshape(-1).to(device=self.device, dtype=torch.float32)
            if x.numel() == 0:
                raise ValueError(f"Fuzzy input '{name}' is empty")
            if batch_size is None:
                batch_size = x.numel()
            elif x.numel() != batch_size:
                raise ValueError(f"Fuzzy input '{name}' has {x.numel()} elements; expected {batch_size}")
            if self.check_finite_inputs and not bool(torch.isfinite(x).all().item()):
                raise ValueError(f"Fuzzy input '{name}' contains NaN or infinity")
            low, high = spec["universe"]
            x = torch.clamp(x, float(low), float(high))
            raw_inputs[name] = x
            fuzzified[name] = {label: getattr(self, kind)(x, params) for label, (kind, params) in spec["mfs"].items()}
        return fuzzified, raw_inputs

    @staticmethod
    def _get_batch_size(fuzzified):
        return next(iter(next(iter(fuzzified.values())).values())).shape[0]

    def _rule_activation(self, antecedents, fuzzified, batch_size):
        activation = torch.ones(batch_size, device=self.device, dtype=torch.float32)
        for antecedent in antecedents:
            name, label = antecedent.split(".", 1)
            activation = torch.minimum(activation, fuzzified[name][label])
        return activation

    def mamdani_inference(self, fuzzified):
        universe = self.output_universe
        batch_size = self._get_batch_size(fuzzified)
        aggregated = torch.zeros((batch_size, universe.numel()), device=self.device, dtype=torch.float32)
        for rule in self.config["rules"]:
            *antecedents, consequent = rule
            activation = self._rule_activation(antecedents, fuzzified, batch_size)
            output_mf = self._cached_output_mf_values[consequent].unsqueeze(0)
            aggregated = torch.maximum(aggregated, torch.minimum(output_mf, activation.unsqueeze(1)))
        numerator = torch.sum(aggregated * universe, dim=1)
        support = torch.sum(aggregated, dim=1)
        output = numerator / support.clamp_min(1e-8)
        return torch.where(support > 1e-8, output, torch.full_like(output, self.default_output))

    def _evaluate_consequent(self, consequent, raw_inputs, batch_size):
        if isinstance(consequent, int):
            return torch.full(
                (batch_size,),
                float(self.config["output_values"][consequent]),
                device=self.device,
                dtype=torch.float32,
            )
        out = torch.zeros(batch_size, device=self.device, dtype=torch.float32)
        for key, coef in consequent.items():
            out = out + (float(coef) if key == "bias" else float(coef) * raw_inputs[key])
        return out

    def sugeno_inference(self, fuzzified, raw_inputs):
        batch_size = self._get_batch_size(fuzzified)
        numerator = torch.zeros(batch_size, device=self.device, dtype=torch.float32)
        denominator = torch.zeros_like(numerator)
        for rule in self.config["rules"]:
            *antecedents, consequent = rule
            activation = self._rule_activation(antecedents, fuzzified, batch_size)
            numerator = numerator + activation * self._evaluate_consequent(consequent, raw_inputs, batch_size)
            denominator = denominator + activation
        output = numerator / denominator.clamp_min(1e-8)
        return torch.where(denominator > 1e-8, output, torch.full_like(output, self.default_output))

    def compute_reward(self, **inputs):
        fuzzified, raw_inputs = self.fuzzify_inputs(inputs)
        if self.mode == "mamdani":
            return self.mamdani_inference(fuzzified)
        return self.sugeno_inference(fuzzified, raw_inputs)

    @torch.no_grad()
    def debug_memberships(self, **inputs):
        fuzzified, _ = self.fuzzify_inputs(inputs)
        return {
            name: {label: value.detach().cpu().tolist() for label, value in mfs.items()}
            for name, mfs in fuzzified.items()
        }
