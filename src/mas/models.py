from collections import defaultdict
from dataclasses import dataclass
from enum import Enum
import json
import logging
import re
from typing import Any

from langchain_core.documents import Document
from pydantic import BaseModel, Field, ValidationError

logger = logging.getLogger(__name__)


class GuardrailValidationError(Exception):
    """Raised when an agent's output is not parsable JSON or has an invalid root structure."""


class ChangeType(str, Enum):
    ADDED = "Added"
    REMOVED = "Removed"
    MODIFIED = "Modified"


class XmlDiffItem(BaseModel):
    line: int = Field(description="Exact 1-based line number from File A")
    type: ChangeType = Field(description="Type of change: Added, Removed, or Modified")
    oldValue: str = Field(default="", description="Original XML line(s) in File A (empty if Added)")
    newValue: str = Field(default="", description="Updated XML line(s) in File B (empty if Removed)")


class XmlDiffOutput(BaseModel):
    changes: list[XmlDiffItem] = Field(default_factory=list)


class CriticVerdict(BaseModel):
    accepted: bool = Field(description="True if the proposed diff is accurate and complete")
    critique: str = Field(default="", description="Specific repair instructions if rejected")


@dataclass
class DiffConflict:
    reason: str
    items: list[dict]


def _is_valid_diff_item(item: XmlDiffItem) -> bool:
    old_s, new_s = item.oldValue.strip(), item.newValue.strip()
    if item.line < 1:
        return False
    if item.type == ChangeType.MODIFIED and (not old_s or not new_s or old_s == new_s):
        return False
    if item.type == ChangeType.ADDED and not new_s:
        return False
    if item.type == ChangeType.REMOVED and not old_s:
        return False
    return True


def validate_diff_json(raw: Any) -> list[dict]:
    """Parse JSON and keep valid diff objects; drop invalid objects, raise on unparsable JSON."""
    if isinstance(raw, XmlDiffOutput):
        raw_items = [item.model_dump(mode="json") for item in raw.changes]
    else:
        if isinstance(raw, str):
            text = raw.strip()
            match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL)
            text = match.group(1).strip() if match else text
            if not text:
                raise GuardrailValidationError("Agent output is empty; expected valid JSON.")
            try:
                data = json.loads(text)
            except json.JSONDecodeError as exc:
                raise GuardrailValidationError(f"Invalid JSON syntax: {exc}") from exc
        elif isinstance(raw, (dict, list)):
            data = raw
        else:
            raise GuardrailValidationError(f"Unsupported agent output type: {type(raw).__name__}")

        if isinstance(data, list):
            raw_items = data
        elif isinstance(data, dict) and isinstance(data.get("changes"), list):
            raw_items = data["changes"]
        else:
            raise GuardrailValidationError("JSON root must be a list or an object with a 'changes' list.")

    valid: list[dict] = []
    for idx, entry in enumerate(raw_items):
        try:
            item = XmlDiffItem.model_validate(entry)
        except ValidationError as exc:
            logger.warning("Dropping invalid diff JSON object at index %d: %s", idx, exc)
            continue
        if not _is_valid_diff_item(item):
            logger.warning("Dropping malformed diff object at index %d: %s", idx, entry)
            continue
        valid.append(item.model_dump(mode="json"))
    return valid


def verify_diff_against_files(
    diffs: list[dict],
    file_a_lines: list[str],
    file_b_reference: str,
) -> tuple[list[dict], list[str], list[str]]:
    """Verify diffs directly against File A lines and File B text (no whitespace normalization)."""
    valid_diffs, line_errors, context_errors = [], [], []

    for item in diffs:
        ok = True
        line_no = int(item["line"])
        kind = str(item["type"]).strip().lower()
        old_val = str(item.get("oldValue", "")).strip()
        new_val = str(item.get("newValue", "")).strip()

        if line_no < 1 or line_no > len(file_a_lines):
            line_errors.append(f"Line {line_no} is out of bounds for File A (1..{len(file_a_lines)}).")
            continue

        actual_a = file_a_lines[line_no - 1].strip()
        if kind in ("removed", "modified"):
            if not old_val or (old_val != actual_a and old_val not in actual_a):
                line_errors.append(f"Line {line_no} oldValue {old_val!r} does not match File A line {actual_a!r}.")
                ok = False
        if kind == "modified" and old_val == new_val:
            line_errors.append(f"Line {line_no} marked Modified, but oldValue and newValue are identical.")
            ok = False
        if kind in ("added", "modified"):
            if not new_val:
                line_errors.append(f"Line {line_no} ({kind}) is missing newValue.")
                ok = False
            elif new_val not in file_b_reference:
                context_errors.append(f"Line {line_no} newValue {new_val!r} was not found in File B.")
                ok = False

        if ok:
            valid_diffs.append(item)

    return valid_diffs, line_errors, context_errors


def attach_line_numbers(chunk: Document, file_a_lines: list[str]) -> str:
    """Prefix every line in `chunk` with its 1-based File A line number (e.g. 'Line 42: <id>1</id>')."""
    meta = chunk.metadata or {}
    start_idx = max(0, int(meta.get("start_line", 1)) - 1)
    chunk_lines = chunk.page_content.splitlines()
    wrappers = int(meta.get("depth", 0)) + (1 if meta.get("sub_chunk") is not None else 0)
    if wrappers * 2 >= len(chunk_lines):
        wrappers = 0

    def matches(idx: int, text: str) -> bool:
        return 0 <= idx < len(file_a_lines) and file_a_lines[idx].strip() == text.strip()

    wrapper_lines: list[int | None] = [None] * wrappers
    cursor = min(start_idx, len(file_a_lines) - 1)
    for i in range(wrappers - 1, -1, -1):
        for idx in range(cursor, -1, -1):
            if matches(idx, chunk_lines[i]):
                wrapper_lines[i] = idx + 1
                cursor = idx - 1
                break

    numbered = [f"Line {ln if ln is not None else '?'}: {chunk_lines[i]}" for i, ln in enumerate(wrapper_lines)]
    body_cursor = start_idx + (1 if wrappers > 0 and wrapper_lines[-1] == start_idx + 1 else 0)
    for line in chunk_lines[wrappers:]:
        found = None
        for idx in range(body_cursor, len(file_a_lines)):
            if matches(idx, line):
                found = idx + 1
                body_cursor = idx + 1
                break
        numbered.append(f"Line {found if found is not None else '?'}: {line}")

    return "\n".join(numbered)


def deduplicate_diffs(diffs: list[dict]) -> list[dict]:
    """Remove no-op entries and exact duplicates, then sort by File A line number."""
    seen: set[tuple[int, str, str, str]] = set()
    cleaned: list[dict] = []
    for item in diffs:
        kind = str(item.get("type", "")).strip()
        kind_l = kind.lower()
        old_val = str(item.get("oldValue", "")).strip()
        new_val = str(item.get("newValue", "")).strip()
        if (
            (kind_l == "modified" and (not old_val or not new_val or old_val == new_val))
            or (kind_l == "added" and not new_val)
            or (kind_l == "removed" and not old_val)
        ):
            continue
        line = int(item["line"])
        key = (line, kind_l, old_val, new_val)
        if key not in seen:
            seen.add(key)
            cleaned.append({"line": line, "type": kind, "oldValue": old_val, "newValue": new_val})
    cleaned.sort(key=lambda d: (d["line"], d["type"]))
    return cleaned


def detect_conflicts(diffs: list[dict]) -> tuple[list[dict], list[DiffConflict]]:
    """Deduplicate exact matches; flag same-line conflicts and cross-worker Removed-vs-Added pairs."""
    unique = deduplicate_diffs(diffs)
    bad_idx: set[int] = set()
    conflicts: list[DiffConflict] = []

    by_line: dict[int, list[int]] = defaultdict(list)
    removed_val: dict[str, list[int]] = defaultdict(list)
    added_val: dict[str, list[int]] = defaultdict(list)
    for idx, item in enumerate(unique):
        by_line[item["line"]].append(idx)
        if item["type"].lower() == "removed" and item["oldValue"]:
            removed_val[item["oldValue"]].append(idx)
        elif item["type"].lower() == "added" and item["newValue"]:
            added_val[item["newValue"]].append(idx)

    for line, indices in by_line.items():
        if len(indices) > 1:
            bad_idx.update(indices)
            conflicts.append(DiffConflict(f"Conflicting edits on File A line {line}", [unique[i] for i in indices]))

    for snippet in set(removed_val) & set(added_val):
        indices = removed_val[snippet] + added_val[snippet]
        bad_idx.update(indices)
        conflicts.append(DiffConflict(f"Marked both Removed and Added: {snippet}", [unique[i] for i in indices]))

    return [item for idx, item in enumerate(unique) if idx not in bad_idx], conflicts
