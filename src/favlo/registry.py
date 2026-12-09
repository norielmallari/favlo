"""Flavor registry. One file under ~/.favlo/models/, never committed.

A flavor is a packed record directory. When the row stores an alias, that
alias is the public id for ``GET /v1/models`` and for ``resolve``. The folder
name is the storage key only. A variant is a sampling suffix on that public id.
``GET /v1/models`` lists language and embeddings rows from this file only. It
does not import pipeline packages to classify a row. ``GET /props`` reads
``has_vision`` from that pipeline's ``chat.py`` without importing it.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn

from favlo.logs import favlo_home

_CARD_FIELDS = ("temperature", "top_p", "top_k", "presence_penalty")
_OPTIONAL_CARD_FIELDS = ("min_p", "repetition_penalty")
DEFAULT_CONTEXT_LENGTH = 131072


def models_dir(root: Path | None = None) -> Path:
    return (root or favlo_home()) / "models"


def registry_path(root: Path | None = None) -> Path:
    return models_dir(root) / "registry.json"


@dataclass
class Selection:
    folder: str
    path: Path
    pipeline: str
    alias: str | None
    requested_id: str
    parent: str
    variant: str | None
    sampling: dict[str, float | int] | None
    kv_cache: str
    resident_percent: float | None
    max_prompt_tokens: int | None
    context_length: int = DEFAULT_CONTEXT_LENGTH
    max_tokens: int | None = None
    mtp: bool = False
    mtp_depth: int = 3
    variants: dict[str, dict[str, Any]] | None = None
    default_variant: str | None = None
    enable_thinking: bool | None = None
    reasoning_effort: str | None = None
    preserve_thinking: bool | None = None
    runtime: str = ""
    pipeline_root: str = ""
    parts: dict[str, Path] | None = None


def device_budget_cap(root: Path | None = None) -> int | None:
    """Byte cap from the root key ``device_budget``. Absent means the live free memory."""
    raw = load_registry(root).get("device_budget")
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
        message = "device_budget must be a positive byte count"
        raise ValueError(message)
    return raw


def load_registry(root: Path | None = None) -> dict[str, Any]:
    path = registry_path(root)
    if not path.is_file():
        return {"version": 1, "models": {}}
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        message = "registry.json is not an object"
        raise ValueError(message)
    data.setdefault("version", 1)
    data.setdefault("models", {})
    default = data.get("default")
    if default is not None and not isinstance(default, str):
        data.pop("default", None)
    embeddings = data.get("embeddings")
    if embeddings is not None and not isinstance(embeddings, str):
        data.pop("embeddings", None)
    if not isinstance(data["models"], dict):
        message = "registry models is not an object"
        raise ValueError(message)
    return data


def model_ttl_override(folder: str | None, root: Path | None = None) -> int | None:
    """Seconds stored on the row, or None when that row leaves the wait to settings.

    Zero closes when the request returns. A missing, negative, or non-integer value is absent.
    """
    if not isinstance(folder, str) or not folder:
        return None
    entry = load_registry(root)["models"].get(folder)
    if not isinstance(entry, dict) or "ttl_seconds" not in entry or entry["ttl_seconds"] is None:
        return None
    value = entry["ttl_seconds"]
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def save_registry(data: dict[str, Any], root: Path | None = None) -> None:
    path = registry_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(tmp, path)


def list_unregistered(root: Path | None = None) -> list[str]:
    directory = models_dir(root)
    if not directory.is_dir():
        return []
    known = set(load_registry(root)["models"])
    found: list[str] = []
    for child in sorted(directory.iterdir()):
        if not child.is_dir() or child.name in known:
            continue
        manifest = child / "manifest.json"
        if not manifest.is_file():
            continue
        try:
            body = json.loads(manifest.read_text())
        except json.JSONDecodeError:
            continue
        if body.get("complete"):
            found.append(child.name)
    return found


def default_llm_id(root: Path | None = None) -> str:
    """The chat model id harnesses and the terminal use when none is named."""
    data = load_registry(root)
    stored = data.get("default")
    if isinstance(stored, str) and stored.strip():
        return stored.strip()
    for _folder, entry in data["models"].items():
        if not isinstance(entry, dict) or not _is_language_model_entry(entry):
            continue
        return _language_model_id(entry, _folder)
    message = "no default language model is registered"
    raise LookupError(message)


def format_listing(root: Path | None = None) -> str:
    data = load_registry(root)
    lines: list[str] = []
    for folder, entry in data["models"].items():
        pipeline = _pipeline_name(entry, folder)
        alias = entry.get("alias") or ""
        kv = entry.get("kv_cache") or "f16"
        alias_text = f"alias {alias}" if alias else "alias"
        enabled, depth = mtp_pair(entry)
        lines.append(f"{folder} pipeline {pipeline} {alias_text} kv {kv} mtp {'on' if enabled else 'off'} depth {depth}")
    for folder in list_unregistered(root):
        lines.append(f"unregistered {folder}")
    return "\n".join(lines)


def add_model(
    folder: str,
    *,
    alias: str | None = None,
    source: str | None = None,
    root: Path | None = None,
    pipeline: str,
    runtime: str,
    pipeline_root: str | None = None,
    max_prompt_tokens: int | None = None,
    kv_cache: str | None = None,
) -> dict[str, Any]:
    data = load_registry(root)
    path = models_dir(root) / folder
    _require_complete(path)
    _check_alias(data, alias, folder)
    if folder in data["models"]:
        message = f"{folder} is already registered"
        raise ValueError(message)
    stored_root = _stored_pipeline_root(pipeline_root, pipeline=pipeline, runtime=runtime)
    entry = _entry(
        alias=alias,
        source=source,
        pipeline=pipeline,
        runtime=runtime,
        pipeline_root=stored_root,
        max_prompt_tokens=max_prompt_tokens,
        directory=str(path),
        kv_cache=kv_cache,
    )
    data["models"][folder] = entry
    _ensure_default_llm(data, folder, alias, entry)
    _ensure_embeddings_default(data, folder, pipeline, runtime, stored_root)
    _ensure_media_default(data, folder, pipeline, runtime, stored_root)
    save_registry(data, root)
    return data


def mtp_pair(entry: Mapping[str, Any]) -> tuple[bool, int]:
    """The row's draft flag and depth. A missing flag is off. A missing depth is 3."""
    enabled = entry.get("mtp", False)
    if not isinstance(enabled, bool):
        message = "mtp must be true or false"
        raise ValueError(message)
    depth = entry.get("mtp_depth", 3)
    if isinstance(depth, bool) or not isinstance(depth, int) or depth < 1:
        message = "mtp_depth must be a positive integer"
        raise ValueError(message)
    return enabled, depth


def model_mtp(folder: str, root: Path | None = None) -> tuple[bool, int]:
    """Draft flag and depth for one registered folder. An unknown folder is off at depth 3."""
    entry = load_registry(root)["models"].get(folder)
    if not isinstance(entry, dict):
        return False, 3
    return mtp_pair(entry)


def set_model_mtp(
    model: str,
    *,
    enabled: bool,
    depth: int | None = None,
    root: Path | None = None,
) -> str:
    """Store the draft flag and depth on the row named by its public id."""
    if not isinstance(enabled, bool):
        message = "mtp must be true or false"
        raise ValueError(message)
    if depth is not None and (isinstance(depth, bool) or not isinstance(depth, int) or depth < 1):
        message = "mtp_depth must be a positive integer"
        raise ValueError(message)
    data = load_registry(root)
    base, _separator, _variant = model.partition(":")
    folder = _folder_for(data, base)
    if folder is None:
        _unknown(model, data)
    entry = data["models"][folder]
    entry["mtp"] = enabled
    if depth is None:
        _enabled, stored = mtp_pair(entry)
        del _enabled
        entry["mtp_depth"] = stored
    else:
        entry["mtp_depth"] = depth
    save_registry(data, root)
    state = "on" if enabled else "off"
    return f"{folder} mtp {state} depth {entry['mtp_depth']}"


def set_alias(folder: str, alias: str | None, root: Path | None = None) -> dict[str, Any]:
    data = load_registry(root)
    entry = data["models"].get(folder)
    if entry is None:
        message = f"{folder} is not registered"
        raise ValueError(message)
    _check_alias(data, alias, folder)
    entry["alias"] = alias
    save_registry(data, root)
    return data


def register_quantized(
    folder: str,
    *,
    source: Path,
    alias: str | None,
    directory: Path,
    root: Path | None = None,
    pipeline: str,
    runtime: str,
    pipeline_root: str | None = None,
    max_prompt_tokens: int | None = None,
    parts: Mapping[str, Path] | None = None,
    kv_cache: str | None = None,
) -> None:
    """Write or update the entry for a record this quantize just produced."""
    data = load_registry(root)
    _check_alias(data, alias, folder)
    source_text = str(source)
    directory_text = str(directory)
    part_text = _part_text(parts)
    current = data["models"].get(folder)
    stored_root = _stored_pipeline_root(
        pipeline_root,
        current.get("pipeline_root") if isinstance(current, dict) else None,
        pipeline=pipeline,
        runtime=runtime,
    )
    thinking = pipeline_enable_thinking(pipeline, runtime=runtime, pipeline_root=stored_root)
    effort = pipeline_reasoning_effort(pipeline, runtime=runtime, pipeline_root=stored_root)
    if current is not None:
        stored = current.get("source")
        if stored and _same_path(stored, source):
            current["directory"] = directory_text
            _merge_parts(current, part_text)
            _write_sampling(current, pipeline, runtime=runtime, pipeline_root=stored_root)
            current["enable_thinking"] = thinking
            if effort is not None:
                current["reasoning_effort"] = effort
            else:
                current.pop("reasoning_effort", None)
            current["runtime"] = runtime
            if kv_cache is not None:
                current["kv_cache"] = kv_cache
            current["pipeline_root"] = stored_root
            current.pop("custom", None)
            if alias is not None:
                current["alias"] = alias
            if max_prompt_tokens is not None:
                current["max_prompt_tokens"] = max_prompt_tokens
            ctx = card_context_length(pipeline, runtime=runtime, pipeline_root=stored_root)
            if ctx is not None:
                current["context_length"] = ctx
            else:
                current.setdefault("context_length", DEFAULT_CONTEXT_LENGTH)
            _ensure_default_llm(data, folder, alias, current)
            _ensure_embeddings_default(data, folder, pipeline, runtime, stored_root)
            _ensure_media_default(data, folder, pipeline, runtime, stored_root)
            save_registry(data, root)
            return
        message = f"{folder} is already registered for a different source"
        raise ValueError(message)
    entry = _entry(
        alias=alias,
        source=source_text,
        pipeline=pipeline,
        runtime=runtime,
        pipeline_root=stored_root,
        max_prompt_tokens=max_prompt_tokens,
        directory=directory_text,
        parts=part_text,
        kv_cache=kv_cache,
    )
    data["models"][folder] = entry
    _ensure_default_llm(data, folder, alias, entry)
    _ensure_embeddings_default(data, folder, pipeline, runtime, stored_root)
    _ensure_media_default(data, folder, pipeline, runtime, stored_root)
    save_registry(data, root)


def component_dir(group: str, name: str, root: Path | None = None) -> Path | None:
    """A shared pack path from ``components.<group>.<name>``. An empty value is unset."""
    data = load_registry(root)
    components = data.get("components")
    if not isinstance(components, dict):
        return None
    body = components.get(group)
    if not isinstance(body, dict):
        return None
    raw = body.get(name)
    if not isinstance(raw, str) or not raw:
        return None
    return Path(raw)


def set_component(group: str, name: str, path: Path, root: Path | None = None) -> None:
    """Record a shared pack path. A path that is already set stays."""
    data = load_registry(root)
    components = data.get("components")
    if not isinstance(components, dict):
        components = {}
        data["components"] = components
    body = components.get(group)
    if not isinstance(body, dict):
        body = {}
        components[group] = body
    current = body.get(name)
    if isinstance(current, str) and current:
        return
    body[name] = str(path)
    save_registry(data, root)


def set_part(folder: str, name: str, path: Path, root: Path | None = None) -> None:
    """Record one quantized component directory on an existing row."""
    data = load_registry(root)
    entry = data["models"].get(folder)
    if entry is None:
        message = f"{folder} is not registered"
        raise ValueError(message)
    _merge_parts(entry, {name: str(path)})
    save_registry(data, root)


def stored_directory(entry: dict[str, Any], folder: str, root: Path | None = None) -> Path:
    """The quantized record stored on the row."""
    stored = entry.get("directory")
    if isinstance(stored, str) and stored:
        return Path(stored)
    return models_dir(root) / folder


def parts_for_directory(path: Path, root: Path | None = None) -> dict[str, Path]:
    """Component directories for the row whose record is ``path``."""
    wanted = path.expanduser().resolve()
    data = load_registry(root)
    for folder, entry in data["models"].items():
        try:
            stored = stored_directory(entry, folder, root).expanduser().resolve()
        except OSError:
            continue
        if stored == wanted:
            return _parts(entry)
    return {}


def refuse_conflicting_destination(folder: str, source: Path, root: Path | None = None) -> None:
    data = load_registry(root)
    current = data["models"].get(folder)
    if current is None:
        return
    stored = current.get("source")
    if stored and not _same_path(stored, source):
        message = f"{folder} is already registered for a different source"
        raise ValueError(message)


def resolve(model: str, *, root: Path | None = None, resident: str | None = None) -> Selection:
    """Map a public registry id onto one folder and an optional sampling row.

    The id is the alias when the row stores one, otherwise the folder. A folder
    name is not accepted when that row has an alias. A pipeline name is not a
    resolve target unless it is that public id. Hyphens and underscores in
    that id name the same row when exactly one row matches.
    """
    del resident
    data = load_registry(root)
    text = model.strip()
    if not text:
        message = "model id is empty"
        raise LookupError(message)
    base, variant = _split_variant(text)
    folder = _folder_for(data, base if variant is not None else text)
    if folder is None:
        _unknown(text, data)
    names = _variant_names(data["models"][folder])
    if variant is not None and variant not in names:
        _unknown(text, data)
    return _selection(data, folder, text, variant, root)


def model_objects(root: Path | None = None, *, resident: str | None = None) -> list[dict[str, Any]]:
    """One public id per registry row, matching what ``resolve`` accepts."""
    data = load_registry(root)
    created = _created(root)
    rows: list[dict[str, Any]] = []
    for folder, entry in data["models"].items():
        name = _public_id(entry, folder)
        rows.append(_object(name, folder, None, entry, created, resident))
        for variant in _variant_names(entry):
            rows.append(_object(f"{name}:{variant}", folder, variant, entry, created, resident))
    return rows


def served_model_objects(
    root: Path | None = None, *, resident: str | None = None
) -> list[dict[str, Any]]:
    """Language and embeddings rows for ``GET /v1/models``.

    Classification reads the registry only. Media rows stay off the list.
    """
    data = load_registry(root)
    created = _created(root)
    rows: list[dict[str, Any]] = []
    for folder, entry in data["models"].items():
        if not isinstance(entry, dict):
            continue
        if not _is_served_model_entry(data, folder, entry):
            continue
        name = _public_id(entry, folder)
        rows.append(_object(name, folder, None, entry, created, resident))
        for variant in _variant_names(entry):
            rows.append(_object(f"{name}:{variant}", folder, variant, entry, created, resident))
    return rows


def model_props(
    model_id: str | None = None,
    root: Path | None = None,
    *,
    resident: str | None = None,
) -> dict[str, Any]:
    """llama.cpp ``/props`` body for one registered language or embeddings id.

    An omitted id uses the resident row, then the registry default. The probe
    does not load the model. ``modalities.vision`` is that pipeline's
    ``has_vision`` constant. Embeddings stay false.
    """
    data = load_registry(root)
    chosen = model_id.strip() if isinstance(model_id, str) and model_id.strip() else None
    if chosen is None:
        chosen = _props_model_id(data, resident, root)
    selection = resolve(chosen, root=root)
    entry = data["models"][selection.folder]
    if not _is_served_model_entry(data, selection.folder, entry):
        message = "not found"
        raise LookupError(message)
    vision = False
    if _is_language_model_entry(entry):
        vision = pipeline_has_vision(
            selection.pipeline,
            runtime=selection.runtime,
            pipeline_root=selection.pipeline_root,
        )
    return {
        "model_alias": selection.parent,
        "default_generation_settings": {"n_ctx": selection.context_length},
        "modalities": {"vision": vision},
    }


def pipeline_has_vision(
    pipeline: str, *, runtime: str, pipeline_root: str | None = None
) -> bool:
    """True when ``chat.py`` defines ``has_vision`` and that method returns ``True``.

    The file is parsed, not imported, so a capability probe does not load Metal.
    A missing file or a method that is not a constant return is false.
    """
    from favlo.cli import pipeline_tree

    path = pipeline_tree(runtime, pipeline=pipeline, pipeline_root=pipeline_root) / "chat.py"
    if not path.is_file():
        return False
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return False
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        for item in node.body:
            if not isinstance(item, ast.FunctionDef) or item.name != "has_vision":
                continue
            returned = [
                stmt.value
                for stmt in item.body
                if isinstance(stmt, ast.Return) and stmt.value is not None
            ]
            if len(returned) != 1 or not isinstance(returned[0], ast.Constant):
                return False
            return returned[0].value is True
    return False


def _props_model_id(data: dict[str, Any], resident: str | None, root: Path | None) -> str:
    if isinstance(resident, str) and resident:
        entry = data["models"].get(resident)
        if isinstance(entry, dict) and _is_served_model_entry(data, resident, entry):
            return _public_id(entry, resident)
    return default_llm_id(root)


def one_model(
    model_id: str, root: Path | None = None, *, resident: str | None = None
) -> dict[str, Any]:
    selection = resolve(model_id, root=root)
    data = load_registry(root)
    entry = data["models"][selection.folder]
    if not _is_served_model_entry(data, selection.folder, entry):
        message = "not found"
        raise LookupError(message)
    created = _created(root)
    return _object(
        selection.requested_id,
        selection.folder,
        selection.variant,
        entry,
        created,
        resident,
    )


def choose_complete(
    *,
    model: str | None,
    record: Path | None,
    root: Path | None = None,
    pipeline: str | None = None,
) -> tuple[Path, Selection | None]:
    """The record ``complete`` and ``bf16`` open. ``record`` wins when passed.

    An omitted model uses the row marked ``pipeline_default`` for ``pipeline``,
    then the first registered folder for that pipeline.
    """
    if record is not None:
        return record, None
    if not pipeline:
        message = "pass the pipeline that owns this command"
        raise LookupError(message)
    data = load_registry(root)
    entries = [
        (folder, entry)
        for folder, entry in data["models"].items()
        if isinstance(entry, dict) and entry.get("pipeline") == pipeline
    ]
    if model:
        selection = resolve(model, root=root)
        return selection.path, selection
    if not entries:
        message = (
            "no registered model\n"
            f"pack a checkpoint: favlo --{pipeline} quantize --source <dir>\n"
            f"or register a record: favlo --{pipeline} models add <folder>"
        )
        raise LookupError(message)
    marked = pipeline_default(pipeline, root)
    if marked:
        for folder, entry in entries:
            if folder == marked:
                record_path = stored_directory(entry, folder, root)
                return record_path, _selection(data, folder, folder, None, root)
    folder, entry = entries[0]
    record_path = stored_directory(entry, folder, root)
    return record_path, _selection(data, folder, folder, None, root)


def _context_length(entry: dict[str, Any]) -> int:
    stored = entry.get("context_length")
    if isinstance(stored, int) and not isinstance(stored, bool) and stored > 0:
        return stored
    return DEFAULT_CONTEXT_LENGTH


def _output_tokens(
    entry: dict[str, Any],
    stored: dict[str, dict[str, Any]],
    variant: str | None,
    default: str | None,
) -> int | None:
    """Completion cap from the selected variant, else the row. Absent means uncapped."""
    names: list[str] = []
    if isinstance(variant, str) and variant:
        names.append(variant)
    elif isinstance(default, str) and default:
        names.append(default)
    for name in names:
        card = stored.get(name)
        if isinstance(card, dict) and "max_tokens" in card and card["max_tokens"] is not None:
            return _token_cap(card.get("max_tokens"))
    if "max_tokens" in entry and entry["max_tokens"] is not None:
        return _token_cap(entry.get("max_tokens"))
    return None


def _token_cap(raw: Any) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        message = "max_tokens must be a non-negative integer"
        raise ValueError(message)
    return raw


def _max_prompt_tokens(entry: dict[str, Any]) -> int | None:
    cap = entry.get("max_prompt_tokens")
    if isinstance(cap, bool) or not isinstance(cap, int):
        return None
    return cap


def _pipeline_name(entry: dict[str, Any], folder: str) -> str:
    pipeline = entry.get("pipeline")
    if not isinstance(pipeline, str) or not pipeline:
        message = f"{folder} has no pipeline"
        raise LookupError(message)
    _require_runtime(entry, folder)
    return pipeline


def _require_runtime(entry: dict[str, Any], folder: str) -> str:
    from favlo.cli import RUNTIMES

    runtime = entry.get("runtime")
    if not isinstance(runtime, str) or not runtime:
        message = f"{folder} has no runtime"
        raise LookupError(message)
    if runtime not in RUNTIMES:
        message = f"{folder} runtime is unknown"
        raise LookupError(message)
    return runtime


def _stored_pipeline_root(
    value: str | None,
    current: str | None = None,
    *,
    pipeline: str,
    runtime: str,
) -> str:
    """The pipeline directory to store. A passed value wins, then the row."""
    for item in (value, current):
        if isinstance(item, str) and item.strip() and item.strip() != "pipelines":
            return item.strip()
    return f"pipelines/{pipeline}/{runtime}"


def pipeline_root_of(entry: Mapping[str, Any] | None) -> str:
    """``pipeline_root`` on a row. An omitted value is ``pipelines/<pipeline>/<runtime>``."""
    if not isinstance(entry, Mapping):
        return "pipelines/pipeline/metal41"
    pipeline = entry.get("pipeline")
    runtime = entry.get("runtime")
    name = pipeline.strip() if isinstance(pipeline, str) and pipeline.strip() else "pipeline"
    kind = runtime.strip() if isinstance(runtime, str) and runtime.strip() else "metal41"
    stored = entry.get("pipeline_root")
    return _stored_pipeline_root(
        None,
        stored if isinstance(stored, str) else None,
        pipeline=name,
        runtime=kind,
    )


_LANGUAGE_VARIANTS = frozenset({"instruct", "thinking", "high", "low", "none"})
_EMBEDDINGS_VARIANTS = frozenset({"embed"})


def _is_language_model_entry(entry: dict[str, Any]) -> bool:
    if _row_sampler(entry) is not None:
        return True
    variants = entry.get("variants")
    if not isinstance(variants, dict):
        return False
    return any(name in variants for name in _LANGUAGE_VARIANTS)


def _is_embeddings_model_entry(
    data: Mapping[str, Any], folder: str, entry: dict[str, Any]
) -> bool:
    """True when this row is the embeddings default or stores an ``embed`` variant."""
    public = _public_id(entry, folder)
    default = _embeddings_value(dict(data))
    if default and default in {folder, public}:
        return True
    variants = entry.get("variants")
    if not isinstance(variants, dict):
        return False
    return any(name in variants for name in _EMBEDDINGS_VARIANTS)


def _is_served_model_entry(
    data: Mapping[str, Any], folder: str, entry: dict[str, Any]
) -> bool:
    """Language and embeddings rows that ``GET /v1/models`` may list."""
    return _is_language_model_entry(entry) or _is_embeddings_model_entry(data, folder, entry)


def _language_variant(entry: dict[str, Any]) -> str:
    """The row's ``default_variant``. The suffix names are not ranked."""
    variants = entry.get("variants")
    if not isinstance(variants, dict) or not variants:
        message = "language model row has no variants"
        raise LookupError(message)
    default = entry.get("default_variant")
    if isinstance(default, str) and default in variants:
        return default
    message = "language model row has no default variant"
    raise LookupError(message)


def _public_id(entry: dict[str, Any], folder: str) -> str:
    """Client-facing id for a row: the alias when set, otherwise the folder."""
    alias = entry.get("alias")
    if isinstance(alias, str) and alias:
        return alias
    return folder


def _language_model_id(entry: dict[str, Any], folder: str) -> str:
    variants = entry.get("variants")
    named = isinstance(variants, dict) and any(name in variants for name in _LANGUAGE_VARIANTS)
    public = _public_id(entry, folder)
    if not named:
        return public
    return f"{public}:{_language_variant(entry)}"


def _ensure_default_llm(
    data: dict[str, Any],
    folder: str,
    alias: str | None,
    entry: dict[str, Any],
) -> None:
    if data.get("default"):
        return
    if not _is_language_model_entry(entry):
        return
    data["default"] = _language_model_id(entry, folder)


_embeddings_misses: set[str] = set()


def embeddings_default(root: Path | None = None) -> str:
    """The folder id for ``POST /v1/embeddings`` when the request omits ``model``.

    An empty ``embeddings`` key is filled from the first registered row whose
    pipeline defines ``handle_embed``, then saved.
    """
    data = load_registry(root)
    stored = _embeddings_value(data)
    if stored:
        return stored
    token = str(registry_path(root))
    if token in _embeddings_misses:
        return ""
    for folder, entry in data["models"].items():
        if not isinstance(entry, dict):
            continue
        pipeline = entry.get("pipeline")
        runtime = entry.get("runtime")
        if not isinstance(pipeline, str) or not isinstance(runtime, str):
            continue
        _ensure_embeddings_default(
            data,
            folder,
            pipeline,
            runtime,
            pipeline_root_of(entry),
        )
        if _embeddings_value(data):
            break
    if _embeddings_value(data):
        save_registry(data, root)
    else:
        _embeddings_misses.add(token)
    return _embeddings_value(data)


def _embeddings_value(data: dict[str, Any]) -> str:
    raw = data.get("embeddings")
    if not isinstance(raw, str):
        return ""
    return raw.strip()


def _ensure_embeddings_default(
    data: dict[str, Any],
    folder: str,
    pipeline: str,
    runtime: str,
    pipeline_root: str,
) -> None:
    """Fill an empty ``embeddings`` key when this pipeline serves embeddings."""
    if _embeddings_value(data) or not _serves_embed(pipeline, runtime, pipeline_root):
        return
    data["embeddings"] = folder


_media_misses: set[str] = set()
_MEDIA_KINDS = ("image", "music", "voice")


def pipeline_default(pipeline: str, root: Path | None = None) -> str:
    """The folder marked ``pipeline_default`` for ``pipeline``, or empty.

    Registry order wins when more than one row for that pipeline is marked.
    """
    if not isinstance(pipeline, str) or not pipeline:
        return ""
    data = load_registry(root)
    for folder, entry in data["models"].items():
        if not isinstance(entry, dict) or entry.get("pipeline") != pipeline:
            continue
        if entry.get("pipeline_default") is True:
            return folder
    return ""


def set_pipeline_default(folder: str, *, enabled: bool = True, root: Path | None = None) -> str:
    """Mark ``folder`` as the pipeline default, or clear that mark.

    Enabling it clears the mark on every other row of the same pipeline.
    """
    data = load_registry(root)
    entry = data["models"].get(folder)
    if not isinstance(entry, dict):
        message = f"{folder} is not registered"
        raise ValueError(message)
    pipeline = entry.get("pipeline")
    if enabled:
        for name, other in data["models"].items():
            if not isinstance(other, dict) or other.get("pipeline") != pipeline:
                continue
            if name == folder:
                other["pipeline_default"] = True
            else:
                other.pop("pipeline_default", None)
    else:
        entry.pop("pipeline_default", None)
    save_registry(data, root)
    return folder


def media_default(kind: str, root: Path | None = None) -> str:
    """The folder id for one media kind when a request omits ``model``.

    An empty ``media`` key is filled from the first registered row whose
    pipeline serves that kind, then saved.
    """
    data = load_registry(root)
    stored = _media_value(data, kind)
    if stored:
        return stored
    token = f"{registry_path(root)}:{kind}"
    if token in _media_misses:
        return ""
    for folder, entry in data["models"].items():
        if not isinstance(entry, dict):
            continue
        pipeline = entry.get("pipeline")
        runtime = entry.get("runtime")
        if not isinstance(pipeline, str) or not isinstance(runtime, str):
            continue
        _ensure_media_default(
            data,
            folder,
            pipeline,
            runtime,
            pipeline_root_of(entry),
        )
        if _media_value(data, kind):
            break
    if _media_value(data, kind):
        save_registry(data, root)
    else:
        _media_misses.add(token)
    return _media_value(data, kind)


def _media_value(data: dict[str, Any], kind: str) -> str:
    raw = data.get("media")
    if not isinstance(raw, dict):
        return ""
    value = raw.get(kind)
    if not isinstance(value, str):
        return ""
    return value.strip()


def _ensure_media_default(
    data: dict[str, Any],
    folder: str,
    pipeline: str,
    runtime: str,
    pipeline_root: str | None,
) -> None:
    """Fill empty ``media`` keys this pipeline serves. A stored key stays."""
    media = data.get("media")
    if media is None:
        media = {}
    elif not isinstance(media, dict):
        return
    wrote = False
    for key in _media_keys(pipeline, runtime, pipeline_root):
        if _media_value({"media": media}, key):
            continue
        media[key] = folder
        wrote = True
    if wrote:
        data["media"] = media


def _media_keys(pipeline: str, runtime: str, pipeline_root: str | None) -> list[str]:
    from favlo.cli import load_pipeline, pipeline_instance
    from favlo.media_pipeline import MediaPipeline, MediaTool

    try:
        module = load_pipeline(pipeline, runtime=runtime, pipeline_root=pipeline_root)
    except Exception:
        return []
    raw: list[Any] | None = None
    try:
        plugin = pipeline_instance(module)
    except TypeError:
        plugin = None
    if isinstance(plugin, MediaPipeline):
        try:
            tools = plugin.mcp_tools()
        except Exception:
            tools = None
        if isinstance(tools, list):
            raw = tools
    if raw is None:
        declare = getattr(module, "mcp_tools", None)
        if not callable(declare):
            return []
        try:
            tools = declare()
        except Exception:
            return []
        if not isinstance(tools, list):
            return []
        raw = tools
    keys: list[str] = []
    for item in raw:
        if isinstance(item, MediaTool):
            handler = item.handler
            name = item.name
        elif isinstance(item, dict):
            handler = item.get("handler")
            name = item.get("name")
        else:
            continue
        call = getattr(module, handler, None) if isinstance(handler, str) else None
        kind = getattr(call, "kind", None)
        if kind == "video":
            key = "t2v" if isinstance(name, str) and "t2v" in name else "i2v"
        elif kind in _MEDIA_KINDS:
            key = str(kind)
        else:
            continue
        if key not in keys:
            keys.append(key)
    return keys


def _serves_embed(pipeline: str, runtime: str, pipeline_root: str | None = None) -> bool:
    from favlo.cli import load_pipeline, pipeline_instance
    from favlo.embeddings_pipeline import EmbeddingsPipeline

    try:
        module = load_pipeline(pipeline, runtime=runtime, pipeline_root=pipeline_root)
    except Exception:
        return False
    try:
        plugin = pipeline_instance(module)
    except TypeError:
        plugin = None
    if isinstance(plugin, EmbeddingsPipeline):
        return True
    return callable(getattr(module, "handle_embed", None))


def _entry(
    *,
    alias: str | None,
    source: str | None,
    pipeline: str,
    runtime: str,
    directory: str,
    pipeline_root: str | None = None,
    max_prompt_tokens: int | None = None,
    parts: dict[str, str] | None = None,
    kv_cache: str | None = None,
) -> dict[str, Any]:
    stored_root = _stored_pipeline_root(pipeline_root, pipeline=pipeline, runtime=runtime)
    thinking = pipeline_enable_thinking(pipeline, runtime=runtime, pipeline_root=stored_root)
    effort = pipeline_reasoning_effort(pipeline, runtime=runtime, pipeline_root=stored_root)
    ctx = card_context_length(pipeline, runtime=runtime, pipeline_root=stored_root)
    entry: dict[str, Any] = {
        "pipeline": pipeline,
        "runtime": runtime,
        "alias": alias,
        "source": source,
        "directory": directory,
        "kv_cache": kv_cache or "f16",
        "resident_percent": None,
        "enable_thinking": thinking,
        "context_length": ctx if ctx is not None else DEFAULT_CONTEXT_LENGTH,
        "pipeline_root": stored_root,
    }
    if effort is not None:
        entry["reasoning_effort"] = effort
    _write_sampling(entry, pipeline, runtime=runtime, pipeline_root=stored_root)
    if parts:
        entry["parts"] = parts
    if max_prompt_tokens is not None:
        entry["max_prompt_tokens"] = max_prompt_tokens
    return entry


def _part_text(parts: Mapping[str, Path] | None) -> dict[str, str] | None:
    if not parts:
        return None
    return {name: str(path) for name, path in parts.items()}


def _merge_parts(entry: dict[str, Any], parts: dict[str, str] | None) -> None:
    if not parts:
        return
    stored = entry.get("parts")
    if not isinstance(stored, dict):
        stored = {}
    stored.update(parts)
    entry["parts"] = stored


def _parts(entry: dict[str, Any]) -> dict[str, Path]:
    raw = entry.get("parts")
    if not isinstance(raw, dict):
        return {}
    found: dict[str, Path] = {}
    for name, path in raw.items():
        if isinstance(name, str) and isinstance(path, str) and path:
            found[name] = Path(path)
    return found


def _require_complete(path: Path) -> None:
    manifest = path / "manifest.json"
    if not manifest.is_file():
        message = f"{path.name} has no manifest.json"
        raise ValueError(message)
    body = json.loads(manifest.read_text())
    if not body.get("complete"):
        message = f"{path.name} is not a finished record"
        raise ValueError(message)


def _check_alias(data: dict[str, Any], alias: str | None, folder: str) -> None:
    if alias is None:
        return
    if ":" in alias or alias == "" or "/" in alias:
        message = f"alias {alias} is not a single name"
        raise ValueError(message)
    if alias == folder or alias in data["models"]:
        message = f"alias {alias} is already a folder name"
        raise ValueError(message)
    for name, entry in data["models"].items():
        if name == folder:
            continue
        if entry.get("alias") == alias:
            message = f"alias {alias} is already used"
            raise ValueError(message)


def _split_variant(text: str) -> tuple[str, str | None]:
    if ":" not in text:
        return text, None
    base, _, suffix = text.rpartition(":")
    if base and suffix:
        return base, suffix
    return text, None


def _unknown(text: str, data: dict[str, Any]) -> NoReturn:
    known = _known_names(data)
    message = f"unknown model {text}"
    if known:
        message = f"{message}; known: {', '.join(known)}"
    raise LookupError(message)


def _id_spelling(text: str) -> str:
    """Public-id spelling with hyphens and underscores treated as one character."""
    return text.replace("-", "_")


def _folder_for(data: dict[str, Any], base: str) -> str | None:
    """Storage folder for a public id. Folder and pipeline names are not aliases.

    An exact public id wins. A hyphen or an underscore that is the only other
    difference matches when one row has that spelling.
    """
    exact: str | None = None
    spelled: list[str] = []
    wanted = _id_spelling(base)
    for folder, entry in data["models"].items():
        public = _public_id(entry, folder)
        if public == base:
            exact = folder
            break
        if _id_spelling(public) == wanted:
            spelled.append(folder)
    if exact is not None:
        return exact
    if len(spelled) == 1:
        return spelled[0]
    return None


def _selection(
    data: dict[str, Any],
    folder: str,
    requested: str,
    variant: str | None,
    root: Path | None,
) -> Selection:
    entry = data["models"][folder]
    stored = _stored_variants(entry)
    default = _default_variant(entry)
    sampling = None
    if variant is not None:
        row = stored.get(variant)
        sampling = _sampling_fields(row) if isinstance(row, dict) else None
    else:
        sampling = _row_sampler(entry)
    alias = entry.get("alias")
    alias_text = alias if isinstance(alias, str) and alias else None
    parent = _public_id(entry, folder)
    percent = entry.get("resident_percent")
    return Selection(
        folder=folder,
        path=stored_directory(entry, folder, root),
        pipeline=_pipeline_name(entry, folder),
        alias=alias_text,
        requested_id=requested,
        parent=str(parent),
        variant=variant,
        sampling=sampling,
        kv_cache=str(entry.get("kv_cache") or "f16"),
        resident_percent=None if percent is None else float(percent),
        max_prompt_tokens=_max_prompt_tokens(entry),
        context_length=_context_length(entry),
        max_tokens=_output_tokens(entry, stored, variant, default),
        mtp=mtp_pair(entry)[0],
        mtp_depth=mtp_pair(entry)[1],
        variants=stored,
        default_variant=default,
        enable_thinking=_enable_thinking(entry),
        reasoning_effort=_resolved_effort(entry, stored, variant, default),
        preserve_thinking=_preserve_thinking(entry),
        runtime=_require_runtime(entry, folder),
        pipeline_root=pipeline_root_of(entry),
        parts=_parts(entry),
    )


def _object(
    model_id: str,
    folder: str,
    variant: str | None,
    entry: dict[str, Any],
    created: int,
    resident: str | None,
) -> dict[str, Any]:
    parent = _public_id(entry, folder)
    row: dict[str, Any] = {
        "id": model_id,
        "object": "model",
        "created": created,
        "owned_by": "favlo",
        "root": folder,
        "pipeline": _pipeline_name(entry, folder),
        "loaded": resident == folder,
        "kv_cache": str(entry.get("kv_cache") or "f16"),
    }
    cap = _max_prompt_tokens(entry)
    if cap is not None:
        row["max_prompt_tokens"] = cap
    row["context_length"] = _context_length(entry)
    enabled, depth = mtp_pair(entry)
    row["mtp"] = enabled
    row["mtp_depth"] = depth
    if variant is not None:
        row["parent"] = parent if ":" not in model_id else model_id.split(":", 1)[0]
        row["variant"] = variant
        variants = entry.get("variants") or {}
        card = variants.get(variant) if isinstance(variants, dict) else None
        row["sampling"] = _sampling_fields(card) if isinstance(card, dict) else {}
        effort = card.get("reasoning_effort") if isinstance(card, dict) else None
        if isinstance(effort, str) and effort:
            row["reasoning_effort"] = effort
    return row


def _known_names(data: dict[str, Any]) -> list[str]:
    return [_public_id(entry, folder) for folder, entry in data["models"].items()]


def _created(root: Path | None) -> int:
    path = registry_path(root)
    if not path.is_file():
        return 0
    return int(path.stat().st_mtime)


def _same_path(stored: str, source: Path) -> bool:
    return Path(stored).expanduser().resolve() == source.expanduser().resolve()


def card_context_length(
    pipeline: str, *, runtime: str, pipeline_root: str | None = None
) -> int | None:
    """``CONTEXT_LENGTH`` on the sampling card, when the pipeline defines one."""
    path = _sampling_path(pipeline, runtime=runtime, pipeline_root=pipeline_root)
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location(f"{pipeline}.{runtime}.sampling_context", path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    value = getattr(module, "CONTEXT_LENGTH", None)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def pipeline_card(
    pipeline: str, *, runtime: str, pipeline_root: str | None = None
) -> dict[str, float | int]:
    """The row sampler from ``CARD`` when the package has no variants."""
    module = _sampling_module(pipeline, runtime=runtime, pipeline_root=pipeline_root)
    return _card_fields(getattr(module, "CARD", None), pipeline)


def _write_sampling(
    entry: dict[str, Any],
    pipeline: str,
    *,
    runtime: str,
    pipeline_root: str | None,
) -> None:
    """Copy the package sampler onto ``entry``.

    A package with no variants stores the card on the row. A package with
    variants keeps those suffixes and does not also store the card on the row.
    """
    variants, default_variant = pipeline_sampling(
        pipeline, runtime=runtime, pipeline_root=pipeline_root
    )
    entry["variants"] = variants
    if default_variant is None:
        entry["default_variant"] = None
        entry.update(
            pipeline_card(pipeline, runtime=runtime, pipeline_root=pipeline_root)
        )
        return
    entry["default_variant"] = default_variant
    for key in _CARD_FIELDS:
        entry.pop(key, None)


def _card_fields(raw: Any, pipeline: str) -> dict[str, float | int]:
    if not isinstance(raw, dict):
        message = f"{pipeline} sampling card must define CARD"
        raise ValueError(message)
    keys = set(raw)
    if not set(_CARD_FIELDS).issubset(keys):
        message = f"{pipeline} CARD must set {', '.join(_CARD_FIELDS)}"
        raise ValueError(message)
    extra = keys - set(_CARD_FIELDS) - set(_OPTIONAL_CARD_FIELDS)
    if extra:
        message = f"{pipeline} CARD has unknown fields: {', '.join(sorted(extra))}"
        raise ValueError(message)
    return _sampling_fields(raw)


def pipeline_sampling(
    pipeline: str, *, runtime: str, pipeline_root: str | None = None
) -> tuple[dict[str, dict[str, Any]], str | None]:
    """Load ``VARIANTS`` and ``DEFAULT_VARIANT`` from ``<package>/sampling.py``.

    The module is loaded by path so registration does not import the pipeline.
    An empty ``VARIANTS`` means the sampler lives on the row via ``CARD``.
    Each named row must set the sampler fields. ``reasoning_effort`` is optional.
    """
    module = _sampling_module(pipeline, runtime=runtime, pipeline_root=pipeline_root)
    raw = getattr(module, "VARIANTS", None)
    default = getattr(module, "DEFAULT_VARIANT", None)
    if isinstance(raw, dict) and not raw:
        _card_fields(getattr(module, "CARD", None), pipeline)
        return {}, None
    if not isinstance(raw, dict) or not raw:
        message = f"{pipeline} sampling card must define VARIANTS"
        raise ValueError(message)
    if not isinstance(default, str) or default not in raw:
        message = f"{pipeline} DEFAULT_VARIANT must name a row in VARIANTS"
        raise ValueError(message)
    variants: dict[str, dict[str, Any]] = {}
    for name, row in raw.items():
        if not isinstance(name, str) or not name or ":" in name:
            message = f"{pipeline} variant name must be a single token"
            raise ValueError(message)
        if not isinstance(row, dict):
            message = f"{pipeline} {name} row must be an object"
            raise ValueError(message)
        keys = set(row)
        if not set(_CARD_FIELDS).issubset(keys):
            message = f"{pipeline} {name} row must set {', '.join(_CARD_FIELDS)}"
            raise ValueError(message)
        extra = keys - set(_CARD_FIELDS) - set(_OPTIONAL_CARD_FIELDS) - {"reasoning_effort"}
        if extra:
            message = f"{pipeline} {name} row has unknown fields: {', '.join(sorted(extra))}"
            raise ValueError(message)
        card: dict[str, Any] = {
            "temperature": float(row["temperature"]),
            "top_p": float(row["top_p"]),
            "top_k": int(row["top_k"]),
            "presence_penalty": float(row["presence_penalty"]),
        }
        card.update(_optional_fields(row))
        effort = row.get("reasoning_effort")
        if isinstance(effort, str) and effort.strip():
            card["reasoning_effort"] = effort.strip().lower()
        variants[name] = card
    return variants, default


def pipeline_enable_thinking(
    pipeline: str, *, runtime: str, pipeline_root: str | None = None
) -> bool:
    """``DEFAULT_THINKING`` on the sampling card. Missing means thinking on."""
    module = _sampling_module(pipeline, runtime=runtime, pipeline_root=pipeline_root)
    value = getattr(module, "DEFAULT_THINKING", True)
    return bool(value)


def pipeline_reasoning_effort(
    pipeline: str, *, runtime: str, pipeline_root: str | None = None
) -> str | None:
    """``DEFAULT_REASONING_EFFORT`` on the sampling card, when the pipeline sets one."""
    module = _sampling_module(pipeline, runtime=runtime, pipeline_root=pipeline_root)
    value = getattr(module, "DEFAULT_REASONING_EFFORT", None)
    if not isinstance(value, str) or not value:
        return None
    return value


def _sampling_module(pipeline: str, *, runtime: str, pipeline_root: str | None = None) -> Any:
    path = _sampling_path(pipeline, runtime=runtime, pipeline_root=pipeline_root)
    if not path.is_file():
        message = f"{pipeline} has no sampling card at {pipeline}/{runtime}/sampling.py"
        raise ValueError(message)
    spec = importlib.util.spec_from_file_location(f"{pipeline}.{runtime}.sampling", path)
    if spec is None or spec.loader is None:
        message = f"{pipeline} sampling card could not be loaded"
        raise ValueError(message)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _variant_names(entry: dict[str, Any]) -> tuple[str, ...]:
    return tuple(_stored_variants(entry))


def _stored_variants(entry: dict[str, Any]) -> dict[str, dict[str, Any]]:
    raw = entry.get("variants")
    if not isinstance(raw, dict):
        return {}
    stored: dict[str, dict[str, Any]] = {}
    for name, row in raw.items():
        if isinstance(name, str) and isinstance(row, dict):
            stored[name] = dict(row)
    return stored


def _row_sampler(entry: dict[str, Any]) -> dict[str, float | int] | None:
    """Sampler fields stored on the row. Missing any field means no row card."""
    if not all(key in entry for key in _CARD_FIELDS):
        return None
    return _sampling_fields(entry)


def _sampling_fields(card: dict[str, Any]) -> dict[str, float | int]:
    """Numeric sampler fields from a variant card."""
    out: dict[str, float | int] = {}
    for key in _CARD_FIELDS:
        if key not in card:
            continue
        value = card[key]
        if key == "top_k":
            out[key] = int(value)
        else:
            out[key] = float(value)
    out.update(_optional_fields(card))
    return out


def sampler_for(selection: Any) -> dict[str, float | int]:
    """Numeric sampler fields stored for this selection.

    A set ``sampling`` dict is that card. Otherwise the card is ``variants``
    at ``variant``, or at ``default_variant`` when the id named no suffix.
    A missing card fails. This does not read ``sampling.py``.
    """
    stored = getattr(selection, "sampling", None)
    if isinstance(stored, dict) and stored:
        return _sampling_fields(stored)
    variants = getattr(selection, "variants", None)
    name = getattr(selection, "variant", None)
    if not isinstance(name, str) or not name:
        name = getattr(selection, "default_variant", None)
    if isinstance(variants, dict) and isinstance(name, str):
        row = variants.get(name)
        if isinstance(row, dict) and row:
            return _sampling_fields(row)
    message = "registry row has no sampling card"
    raise LookupError(message)


def sampler_at(path: Path, *, root: Path | None = None) -> dict[str, float | int]:
    """The default sampler for the row whose record is ``path``."""
    from types import SimpleNamespace

    data = load_registry(root)
    wanted = path.expanduser().resolve()
    for folder, entry in data["models"].items():
        try:
            stored = stored_directory(entry, folder, root).expanduser().resolve()
        except OSError:
            continue
        if stored != wanted:
            continue
        return sampler_for(
            SimpleNamespace(
                sampling=_row_sampler(entry),
                variant=None,
                variants=_stored_variants(entry),
                default_variant=_default_variant(entry),
            )
        )
    message = "registry row has no sampling card"
    raise LookupError(message)


def _optional_fields(card: dict[str, Any]) -> dict[str, float]:
    """Min-p and repetition penalty when a card sets them. Absent means unset."""
    out: dict[str, float] = {}
    if "min_p" in card and card["min_p"] is not None:
        value = float(card["min_p"])
        if value < 0.0 or value > 1.0:
            message = "min_p must be between 0 and 1"
            raise ValueError(message)
        out["min_p"] = value
    if "repetition_penalty" in card and card["repetition_penalty"] is not None:
        value = float(card["repetition_penalty"])
        if value <= 0.0:
            message = "repetition_penalty must be positive"
            raise ValueError(message)
        out["repetition_penalty"] = value
    return out


def _default_variant(entry: dict[str, Any]) -> str | None:
    name = entry.get("default_variant")
    if isinstance(name, str) and name in _stored_variants(entry):
        return name
    return None


def _enable_thinking(entry: dict[str, Any]) -> bool | None:
    if "enable_thinking" not in entry:
        return None
    return bool(entry.get("enable_thinking"))


def _preserve_thinking(entry: dict[str, Any]) -> bool | None:
    if "preserve_thinking" not in entry:
        return None
    value = entry.get("preserve_thinking")
    if not isinstance(value, bool):
        message = "preserve_thinking must be true or false"
        raise ValueError(message)
    return value


def _reasoning_effort(entry: dict[str, Any]) -> str | None:
    name = entry.get("reasoning_effort")
    if isinstance(name, str) and name:
        return name
    return None


def _resolved_effort(
    entry: dict[str, Any],
    stored: dict[str, dict[str, Any]],
    variant: str | None,
    default: str | None,
) -> str | None:
    """Effort from the selected variant card, else the default card, else the row."""
    names: list[str] = []
    if isinstance(variant, str) and variant:
        names.append(variant)
    elif isinstance(default, str) and default:
        names.append(default)
    for name in names:
        card = stored.get(name)
        if not isinstance(card, dict):
            continue
        effort = card.get("reasoning_effort")
        if isinstance(effort, str) and effort.strip():
            return effort.strip().lower()
    return _reasoning_effort(entry)


def _sampling_path(pipeline: str, *, runtime: str, pipeline_root: str | None) -> Path:
    from favlo.cli import pipeline_tree, serving_runtime

    chosen = serving_runtime(pipeline, runtime)
    directory = pipeline_tree(chosen, pipeline=pipeline, pipeline_root=pipeline_root)
    card = directory / "sampling.py"
    if card.is_file():
        return card
    if chosen == "portable":
        entry = pipeline_tree("portable", pipeline=pipeline, pipeline_root=None)
        if (entry / "sampling.py").is_file():
            return entry / "sampling.py"
    return card


def _repo_root() -> Path:
    override = os.environ.get("FAVLO_ROOT")
    if override:
        return Path(override)
    for parent in Path(__file__).resolve().parents:
        marker = parent / "src" / "favlo" / "cli.py"
        if (parent / "pyproject.toml").is_file() and marker.is_file():
            return parent
    message = "favlo package is not inside a checkout"
    raise FileNotFoundError(message)
