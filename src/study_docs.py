"""Locate the study documents that feed the extraction pipeline.

Groups are tier1..tier4 and ``mixed`` (studies whose WWC outcomes carry different
tiers). Sources per group:

1. data/raw/<group>/scraped/<wwc_id>/<document>   studies placed by their WWC outcome
                                                   tiers (scraper output)
2. data/raw/<tier>/studies/*.pdf|.html             manual downloads not yet matched to a
                                                   WWC page (labelled by their folder)

A manual download that a scraped folder holds a copy of is used only through that
folder, so it is counted in the group its WWC outcomes call for. Byte-identical
duplicates are listed once. data/rejected/ is never read.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Optional

DOC_SUFFIXES = (".pdf", ".html")
GROUPS = ("tier1", "tier2", "tier3", "tier4", "mixed")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _scraped_documents(raw_dir: Path, group: str) -> list[tuple[str, Path]]:
    out = []
    root = raw_dir / group / "scraped"
    for folder in sorted(p for p in root.iterdir() if p.is_dir()) if root.exists() else []:
        meta = folder / "metadata.json"
        if not meta.exists():
            continue
        name = json.loads(meta.read_text()).get("document")
        if name and (folder / name).is_file():
            out.append((folder.name, folder / name))
    return out


@lru_cache(maxsize=8)
def _claimed_hashes(raw_dir: Path) -> frozenset[str]:
    """Hashes of every document held in any scraped folder."""
    return frozenset(_sha(p) for g in GROUPS for _, p in _scraped_documents(raw_dir, g))


def study_documents(raw_dir: Path, group: str) -> list[tuple[str, Path]]:
    """(study_id, path) for every distinct study document of a group."""
    claimed = _claimed_hashes(raw_dir)
    candidates: list[tuple[Path, Optional[str]]] = [
        (p, wwc_id) for wwc_id, p in _scraped_documents(raw_dir, group)]
    studies = raw_dir / group / "studies"
    if studies.exists():
        candidates += [(p, None) for p in sorted(studies.iterdir())
                       if p.is_file() and p.suffix.lower() in DOC_SUFFIXES
                       and _sha(p) not in claimed]

    out: list[tuple[str, Path]] = []
    seen_hashes: set[str] = set()
    seen_ids: set[str] = set()
    for path, wwc_id in candidates:
        digest = _sha(path)
        if digest in seen_hashes:
            continue
        seen_hashes.add(digest)
        study_id = path.stem
        if study_id in seen_ids and wwc_id:
            study_id = f"{study_id}_wwc{wwc_id}"
        seen_ids.add(study_id)
        out.append((study_id, path))
    return out


def find_study_document(raw_dir: Path, group: str, study_id: str) -> Optional[Path]:
    for sid, path in study_documents(raw_dir, group):
        if sid == study_id:
            return path
    return None
