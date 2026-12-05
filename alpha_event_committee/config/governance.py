"""Preregistration governance and SHA-256 tamper detection.

Ensures frozen parameters (universes, hurdles, GO/KILL thresholds) cannot silently
drift during replay or live evaluation.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict

CONFIG_DIR = Path(__file__).resolve().parent
DEFAULT_PREREG_PATH = CONFIG_DIR / "preregistration.json"
DEFAULT_SEAL_PATH = CONFIG_DIR / "preregistration.sha256"


class PreregistrationIntegrityError(RuntimeError):
    """Raised when preregistration.json does not match its SHA-256 seal."""


def compute_canonical_sha256(path: Path = DEFAULT_PREREG_PATH) -> str:
    """Compute SHA-256 over canonicalized JSON to stay OS/newline independent."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    canonical = json.dumps(raw, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def seal_preregistration(
    prereg_path: Path = DEFAULT_PREREG_PATH,
    seal_path: Path = DEFAULT_SEAL_PATH,
) -> str:
    """Write the SHA-256 seal file for preregistration.json."""
    digest = compute_canonical_sha256(prereg_path)
    seal_path.write_text(f"{digest}  {prereg_path.name}\n", encoding="utf-8")
    return digest


def read_seal(seal_path: Path = DEFAULT_SEAL_PATH) -> str:
    """Read expected hex digest from seal file."""
    if not seal_path.exists():
        raise PreregistrationIntegrityError(f"Missing seal file: {seal_path}")
    first_line = seal_path.read_text(encoding="utf-8").strip().splitlines()[0]
    digest = first_line.split()[0].strip().lower()
    if len(digest) != 64:
        raise PreregistrationIntegrityError(f"Malformed SHA-256 seal in {seal_path}")
    return digest


def verify_and_load_preregistration(
    prereg_path: Path = DEFAULT_PREREG_PATH,
    seal_path: Path = DEFAULT_SEAL_PATH,
) -> Dict[str, Any]:
    """Verify SHA-256 integrity seal before returning preregistration config."""
    expected = read_seal(seal_path)
    actual = compute_canonical_sha256(prereg_path)
    if actual != expected:
        raise PreregistrationIntegrityError(
            f"Preregistration SHA-256 mismatch! expected={expected}, actual={actual}. "
            "Do not silently mutate frozen parameters; bump version and re-seal explicitly."
        )
    data: Dict[str, Any] = json.loads(prereg_path.read_text(encoding="utf-8"))
    data["_prereg_sha256"] = actual
    return data

