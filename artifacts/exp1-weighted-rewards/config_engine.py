"""Generic composition and grid expansion for exp1 launch configs.

The package has two data inputs:

* ``base_config.json`` -- one complete, fixed run configuration;
* ``sweep.json`` -- fixed overrides and a Cartesian grid keyed by dotted
  config paths.

Nothing in this module contains experiment parameter values.  It only
implements the small Hydra-like machinery: deep merge, dotted-path access,
``${path}`` interpolation, ordered grid expansion, and run-id rendering.
"""

from __future__ import annotations

import copy
import json
import re
import string
from pathlib import Path
from typing import Any, Iterator, Mapping


DESCRIPTION = "Generic base-config/sweep resolver."
REFERENCE = re.compile(r"\$\{([^{}]+)\}")
SERIES_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


def read(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


read_json = read


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge dicts; lists and scalars replace their value."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _parts(path: str) -> list[str]:
    if not isinstance(path, str) or not path.strip():
        raise ValueError(f"Config path must be a non-empty string, got {path!r}.")
    parts = path.split(".")
    if any(part == "" for part in parts):
        raise ValueError(f"Config path has an empty segment: {path!r}.")
    return parts


def get_path(config: Any, path: str) -> Any:
    """Resolve a dotted path, including list indices (``a.b.1.c``)."""
    value = config
    for part in _parts(path):
        if isinstance(value, Mapping):
            if part not in value:
                raise KeyError(f"Missing config path segment {part!r} in {path!r}.")
            value = value[part]
        elif isinstance(value, list):
            if not part.isdigit():
                raise KeyError(f"Expected a list index at {part!r} in {path!r}.")
            index = int(part)
            if index >= len(value):
                raise IndexError(f"List index {index} out of range in {path!r}.")
            value = value[index]
        else:
            raise KeyError(f"Cannot descend into {type(value).__name__} at {part!r} in {path!r}.")
    return value


def _set_path(config: Any, path: str, value: Any) -> None:
    parts = _parts(path)
    current = config
    for part in parts[:-1]:
        if isinstance(current, Mapping):
            if part not in current:
                current[part] = {}
            current = current[part]
        elif isinstance(current, list):
            if not part.isdigit():
                raise KeyError(f"Expected a list index at {part!r} in {path!r}.")
            index = int(part)
            if index >= len(current):
                raise IndexError(f"List index {index} out of range in {path!r}.")
            current = current[index]
        else:
            raise KeyError(f"Cannot descend into {type(current).__name__} at {part!r} in {path!r}.")
    last = parts[-1]
    if isinstance(current, Mapping):
        current[last] = copy.deepcopy(value)
    elif isinstance(current, list):
        if not last.isdigit():
            raise KeyError(f"Expected a list index at {last!r} in {path!r}.")
        index = int(last)
        if index >= len(current):
            raise IndexError(f"List index {index} out of range in {path!r}.")
        current[index] = copy.deepcopy(value)
    else:
        raise KeyError(f"Cannot set {path!r} on {type(current).__name__}.")


def apply_override(config: Any, path: str, value: Any) -> None:
    """Apply one path override.  A dict value deep-merges into a dict target."""
    if isinstance(value, Mapping):
        try:
            current = get_path(config, path)
        except (KeyError, IndexError):
            current = None
        if isinstance(current, Mapping):
            _set_path(config, path, deep_merge(current, value))
            return
    _set_path(config, path, value)


def apply_overrides(config: Any, overrides: Mapping[str, Any]) -> None:
    for path, value in overrides.items():
        apply_override(config, path, value)


def resolve_references(config: Any) -> Any:
    """Resolve ``${dotted.path}`` references in a deep copy of the config."""
    root = copy.deepcopy(config)

    def resolve_value(value: Any, active: frozenset[str]) -> Any:
        if isinstance(value, Mapping):
            return {key: resolve_value(item, active) for key, item in value.items()}
        if isinstance(value, list):
            return [resolve_value(item, active) for item in value]
        if not isinstance(value, str):
            return value
        match = REFERENCE.fullmatch(value)
        if match:
            return copy.deepcopy(resolve_path(match.group(1), active))
        if REFERENCE.search(value) is None:
            return value
        return REFERENCE.sub(
            lambda found: str(resolve_path(found.group(1), active)), value
        )

    def resolve_path(path: str, active: frozenset[str]) -> Any:
        if path in active:
            raise ValueError(f"Cycle while resolving reference to {path!r}.")
        value = get_path(root, path)
        return resolve_value(value, active | {path})

    return resolve_value(root, frozenset())


class _ConfigFormatter(string.Formatter):
    def __init__(self, config: Mapping[str, Any], index: int) -> None:
        self.config = config
        self.index = index

    def get_field(self, field_name: str, args: Any, kwargs: Any) -> tuple[Any, str]:
        if field_name == "index":
            return self.index, field_name
        if not field_name:
            raise ValueError("run_id_template contains an empty field.")
        return get_path(self.config, field_name), field_name


def format_run_id(template: str | None, config: Mapping[str, Any], index: int) -> str:
    """Render a run id from a dotted-path template.

    Examples: ``{task01.weights.0:g}``, ``{method.gflow.objective}`` or
    ``{index:04d}``.  A missing template falls back to ``run-0000``.
    """
    if template is None:
        return f"run-{index:04d}"
    rendered = _ConfigFormatter(config, index).vformat(template, (), {})
    if not SERIES_NAME.fullmatch(rendered):
        raise ValueError(
            f"run_id_template rendered an unsafe run id {rendered!r}; "
            "use only letters, digits, dot, underscore, or hyphen."
        )
    return rendered


def validate_series_name(value: Any) -> str:
    name = str(value).strip()
    if not name or name in {".", ".."} or not SERIES_NAME.fullmatch(name):
        raise ValueError(
            "series_name must be a non-empty filesystem-safe name containing only "
            "letters, digits, dot, underscore, or hyphen."
        )
    return name


def expand_configs(
    base_document: Mapping[str, Any],
    sweep: Mapping[str, Any],
) -> Iterator[tuple[int, dict[str, Any], dict[str, Any]]]:
    """Yield ``(index, config, row)`` for the expanded sweep.

    ``base_document`` is the v2 envelope (``{"version": 2, "config": {...}}``).
    ``sweep`` has optional ``overrides``, optional ``cases``, and a ``grid``
    mapping dotted path -> list of candidate values.  ``grid_order`` controls
    which axis varies fastest; ``cases`` is the outer axis.
    """
    if int(base_document.get("version", 0)) != 2:
        raise ValueError("base_config.json must have version 2.")
    if "config" not in base_document or not isinstance(base_document["config"], Mapping):
        raise ValueError("base_config.json must contain a 'config' object.")
    if int(sweep.get("version", 0)) != 2:
        raise ValueError("sweep.json must have version 2.")
    validate_series_name(sweep.get("series_name"))
    base = base_document["config"]
    fixed = sweep.get("overrides") or {}
    cases = sweep.get("cases")
    if cases is None:
        cases = [{}]
    if not isinstance(cases, list) or not all(isinstance(case, Mapping) for case in cases):
        raise ValueError("sweep.cases must be a list of override objects.")
    grid = sweep.get("grid") or {}
    if not isinstance(grid, Mapping):
        raise ValueError("sweep.grid must be an object mapping dotted paths to lists.")
    order = sweep.get("grid_order", list(grid.keys()))
    if not isinstance(order, list) or sorted(order) != sorted(grid.keys()):
        raise ValueError("sweep.grid_order must list exactly the keys of sweep.grid.")
    for path, values in grid.items():
        if not isinstance(values, list):
            raise ValueError(f"sweep.grid[{path!r}] must be a list of candidate values.")
        if not values:
            raise ValueError(f"sweep.grid[{path!r}] has no candidate values.")
    columns = sweep.get("columns") or {}
    if not isinstance(columns, Mapping):
        raise ValueError("sweep.columns must be an object mapping column names to paths.")
    template = sweep.get("run_id_template")

    def expand_case(
        case: Mapping[str, Any], base_config: dict[str, Any], axis_index: int
    ) -> Iterator[dict[str, Any]]:
        if axis_index == len(order):
            yield base_config
            return
        path = order[axis_index]
        for value in grid[path]:
            candidate = copy.deepcopy(base_config)
            apply_override(candidate, path, value)
            yield from expand_case(case, candidate, axis_index + 1)

    index = 0
    seen_ids: set[str] = set()
    for case in cases:
        start = copy.deepcopy(base)
        apply_overrides(start, fixed)
        apply_overrides(start, case)
        for config in expand_case(case, start, 0):
            resolved = resolve_references(config)
            run_id = format_run_id(template, resolved, index)
            if run_id in seen_ids:
                raise ValueError(f"run_id_template produced duplicate run id {run_id!r}.")
            seen_ids.add(run_id)
            row = {
                "index": index,
                "run_id": run_id,
                "series_name": validate_series_name(sweep.get("series_name")),
                "columns": {name: get_path(resolved, path) for name, path in columns.items()},
            }
            yield index, resolved, row
            index += 1


def grid_rows(base_document: Mapping[str, Any], sweep: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [row for _, _, row in expand_configs(base_document, sweep)]


def resolve_row(
    base_document: Mapping[str, Any], sweep: Mapping[str, Any], index: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Resolve one array index to ``(config, row)``."""
    for current, config, row in expand_configs(base_document, sweep):
        if current == int(index):
            return config, row
    raise IndexError(f"Grid index {index} is outside the expanded sweep.")
