"""Scrape orchestration, storage layout and manifests.

Where a study goes is decided from the outcome-level ESSA tiers on its WWC page
(see ``findings.py``), not from the search list it was found in:

* every rated outcome has the same tier  -> data/raw/<tier>/scraped/<wwc_id>/
* rated outcomes have different tiers    -> data/raw/mixed/scraped/<wwc_id>/
* the research study could not be obtained -> data/rejected/<wwc_id>/

    data/raw/<group>/scraped/<wwc_id>/
        <ERIC-ID|wwc<id>|manual name>.pdf|.html   the study document (pipeline input)
        findings.json                              one entry per WWC outcome with its
                                                   ESSA tier (extraction targets)
        detail.html                                WWC review page
        metadata.json                              provenance + every URL tried
    data/rejected/<wwc_id>/                        same, minus the study document
        alternate.pdf|.html                        other version, if found (--exact-only)

A folder under ``scraped/`` always contains the study document. Study IDs with a folder
under ``data/rejected/`` are skipped on later runs (unless ``retry_failed``).

Manually downloaded files in ``data/raw/<tier>/studies/`` are never moved or modified;
when a WWC page matches one, a copy goes into the study's ``scraped/`` folder.

    data/raw/scrape_manifest.csv        one row per study (scraped and rejected)
    data/raw/outcome_ratings.json       all studies' findings.json in one file
    data/rejected/rejected_studies.csv  rejected studies with URLs for manual download
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from .findings import GROUPS, classify
from .http import Fetcher
from .resolver import Accepted, Resolver
from .sources import eric_lookup
from .textutil import (
    ERIC_ID_RE,
    head_windows,
    normalize,
    significant_tokens,
    title_in_windows,
    title_similarity,
    token_coverage,
)
from .validate import extract_text, llm_available
from .wwc import (
    ALL_STUDIES_URL,
    EVIDENCE_TIER_IDS,
    SEARCH_URLS,
    WWCStudy,
    list_tier_studies,
    lookup_tier,
    parse_search_page,
    parse_study_page,
)

TARGET_PER_TIER = 50
DONE_STATUSES = {"saved", "saved_alternate", "manual_download"}
DOC_SUFFIXES = {".pdf", ".html"}
FINDINGS_FILE = "findings.json"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_meta(folder: Path) -> dict:
    path = folder / "metadata.json"
    return json.loads(path.read_text()) if path.exists() else {}


def study_document(folder: Path) -> Optional[Path]:
    """The study document inside a scraped/<wwc_id> folder, if there is one."""
    name = _read_meta(folder).get("document")
    return folder / name if name and (folder / name).is_file() else None


class ExistingStudies:
    """Index of the manually downloaded documents in every tier's studies/ folder."""

    def __init__(self, studies_dirs: list[Path]):
        self.files = [p for d in studies_dirs if d.exists() for p in d.rglob("*")
                      if p.is_file() and p.suffix.lower() in DOC_SUFFIXES]
        self.by_stem = {p.stem.upper(): p for p in self.files}
        self._hashes: Optional[dict[str, Path]] = None
        self._heads: Optional[dict[Path, list[set[str]]]] = None

    def _hash_index(self) -> dict[str, Path]:
        if self._hashes is None:
            self._hashes = {_sha256(p.read_bytes()): p for p in self.files}
        return self._hashes

    def _head_index(self) -> dict[Path, list[set[str]]]:
        """Title-window token sets of the opening pages of every existing document."""
        if self._heads is None:
            self._heads = {}
            for p in self.files:
                try:
                    kind = "pdf" if p.suffix.lower() == ".pdf" else "html"
                    doc = extract_text(p.read_bytes(), kind)
                    self._heads[p] = head_windows(doc.head[:15000], doc.page_title)
                except Exception:
                    self._heads[p] = []
        return self._heads

    def match_study(self, study: WWCStudy) -> Optional[Path]:
        for eid in study.eric_ids:
            if eid.upper() in self.by_stem:
                return self.by_stem[eid.upper()]
        if study.title:
            for path, windows in self._head_index().items():
                if windows and title_in_windows(study.title, windows) >= 0.9:
                    return path
        return None

    def match_bytes(self, content: bytes) -> Optional[Path]:
        return self._hash_index().get(_sha256(content))


class Scraper:
    def __init__(self, data_dir: Path, *, use_llm: Optional[bool] = None,
                 use_agent: Optional[bool] = None, accept_alternates: bool = True,
                 retry_failed: bool = False, refresh: bool = False,
                 include_supplemental: bool = False,
                 log: Callable[[str], None] = print):
        have_key = llm_available()
        self.use_llm = have_key if use_llm is None else (use_llm and have_key)
        self.use_agent = self.use_llm if use_agent is None else (use_agent and have_key)
        self.data_dir = data_dir
        self.raw_dir = data_dir / "raw"
        self.rejected_dir = data_dir / "rejected"
        self.accept_alternates = accept_alternates
        self.retry_failed = retry_failed
        self.refresh = refresh
        self.include_supplemental = include_supplemental
        self.log = log
        self.fetcher = Fetcher()
        self.resolver = Resolver(self.fetcher, use_llm=self.use_llm, log=log)
        self._agent = None
        self._existing: Optional[ExistingStudies] = None
        self._reconciled = False
        self._reparse = False

    @property
    def agent(self):
        if self._agent is None:
            from .agent import StudyAgent

            self._agent = StudyAgent(self.resolver, self.accept_alternates, log=self.log)
        return self._agent

    @property
    def existing(self) -> ExistingStudies:
        if self._existing is None:
            self._existing = ExistingStudies(
                [self.raw_dir / t / "studies" for t in SEARCH_URLS])
        return self._existing

    # -- locations ---------------------------------------------------------
    def scraped_dir(self, group: str, wwc_id: str) -> Path:
        return self.raw_dir / group / "scraped" / wwc_id

    def scraped_folders(self, wwc_id: str) -> list[Path]:
        return [p for p in (self.scraped_dir(g, wwc_id) for g in GROUPS) if p.is_dir()]

    def is_rejected(self, wwc_id: str) -> bool:
        return (self.rejected_dir / wwc_id).is_dir()

    def done_folder(self, wwc_id: str) -> Optional[Path]:
        return next((f for f in self.scraped_folders(wwc_id) if study_document(f)), None)

    # -- outcomes ----------------------------------------------------------
    def _write_meta(self, folder: Path, meta: dict) -> dict:
        (folder / "metadata.json").write_text(json.dumps(meta, indent=2))
        return meta

    def _accept(self, folder: Path, meta: dict, status: str, name: str, content: bytes) -> dict:
        """Store the study document in the scraped folder; clear any old rejection."""
        (folder / name).write_bytes(content)
        meta.update(status=status, document=name)
        meta.pop("rejection_reason", None)
        old = self.rejected_dir / folder.name
        if old.is_dir():
            shutil.rmtree(old)
        self.log(f"    {status}: {folder.parent.parent.name}/scraped/{folder.name}/{name}")
        return self._write_meta(folder, meta)

    def _reject(self, folder: Path, meta: dict, reason: str) -> dict:
        """Move the study folder to data/rejected/<wwc_id>/."""
        meta.update(status="rejected", rejection_reason=reason, document=None,
                    rejected_at=_now())
        self._write_meta(folder, meta)
        self.rejected_dir.mkdir(parents=True, exist_ok=True)
        dest = self.rejected_dir / folder.name
        if dest.exists():
            shutil.rmtree(dest)
        shutil.move(str(folder), str(dest))
        self.log(f"    rejected ({reason}) -> {dest}")
        return meta

    def _accept_document(self, study: WWCStudy, folder: Path, meta: dict,
                         acc: Accepted) -> dict:
        meta.update(source_url=acc.final_url, found_via=acc.via,
                    validation=acc.validation.to_dict())
        manual = self.existing.match_bytes(acc.content)
        if manual:  # byte-identical to a manual download: keep its name
            meta["manual_source"] = str(manual)
            return self._accept(folder, meta, "manual_download", manual.name, acc.content)
        ext = ".pdf" if acc.kind == "pdf" else ".html"
        status = "saved_alternate" if acc.validation.verdict == "alternate" else "saved"
        return self._accept(folder, meta, status, f"{acc.eric_id or 'wwc' + study.wwc_id}{ext}",
                            acc.content)

    def _apply_classification(self, folder: Path, meta: dict, study: dict, html: str) -> str:
        """Write findings.json and record the placement in the metadata."""
        wwc_id = study.get("wwc_id") or folder.name
        result = classify(html, wwc_study_id=wwc_id, fallback_tier=meta.get("search_tier"),
                          include_supplemental=self.include_supplemental)
        payload = {"wwc_id": wwc_id, "title": study.get("title"),
                   "citation": study.get("citation"),
                   "wwc_url": study.get("url") or meta.get("wwc_url"),
                   "eric_ids": study.get("eric_ids") or [],
                   "search_tier": meta.get("search_tier"), **result}
        (folder / FINDINGS_FILE).write_text(json.dumps(payload, indent=2))
        for w in result["warnings"]:
            if not w.startswith("page has"):
                self.log(f"    [WARN] WWC {wwc_id}: {w}")
        meta.update(group=result["group"], outcome_tiers=result["outcome_tiers"],
                    tier_counts={t: n for t, n in result["tier_counts"].items() if n},
                    n_outcomes=result["n_outcomes"], review=result["review"],
                    placement_basis=result["decision_basis"])
        return result["group"]

    # -- one study ---------------------------------------------------------
    def scrape_study(self, url: str, search_tier: Optional[str],
                     allow_rejected: bool = False, manual: Optional[Path] = None) -> dict:
        """Scrape one WWC page. `manual`: a manual download known to be this study."""
        wwc_id = url.rstrip("/").rsplit("/", 1)[-1]
        if self.is_rejected(wwc_id) and not (self.retry_failed or allow_rejected):
            self.log(f"  WWC {wwc_id}: in data/rejected/, skipped")
            return {"wwc_url": url, "status": "skipped_rejected"}

        meta: dict = {"wwc_url": url, "search_tier": search_tier, "scraped_at": _now(),
                      "document": None}
        page = self.fetcher.get(url)
        if not page.ok:  # transient: nothing stored, retried next run
            self.log(f"  WWC {wwc_id}: could not load page ({page.status} {page.error or ''})")
            return {**meta, "status": "error", "error": f"{page.status} {page.error or ''}"}
        study = parse_study_page(page.text, url, search_tier or "")

        for stale in self.scraped_folders(study.wwc_id):  # earlier/incomplete attempts
            shutil.rmtree(stale)
        staging = self.raw_dir / "_staging" / study.wwc_id
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True)
        (staging / "detail.html").write_bytes(page.content)
        meta["study"] = study.to_dict()
        group = self._apply_classification(staging, meta, meta["study"], page.text)
        folder = self.scraped_dir(group, study.wwc_id)
        folder.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(staging), str(folder))
        try:
            staging.parent.rmdir()  # remove the empty staging area
        except OSError:
            pass
        self.log(f"  WWC {study.wwc_id} [{group}; outcomes {meta['tier_counts'] or '-'}]: "
                 f"{study.title[:80]}")

        try:
            manual = manual or self.existing.match_study(study)
            if manual:
                meta["manual_source"] = str(manual)
                return self._accept(folder, meta, "manual_download", manual.name,
                                    manual.read_bytes())

            resolution = self.resolver.resolve(study)
            meta["attempts"] = [a.to_dict() for a in resolution.attempts]
            accepted, alternate = resolution.primary, resolution.alternate

            if accepted is None and self.use_agent:
                self.log("    resolver found no primary document; asking the agent")
                outcome = self.agent.run(study, resolution)
                meta["agent"] = {"stop": outcome.stop, "note": outcome.note,
                                 "gave_up_reason": outcome.gave_up_reason,
                                 "manual_urls": outcome.manual_urls,
                                 "attempts": [a.to_dict() for a in outcome.attempts]}
                accepted = outcome.accepted
                alternate = alternate or self.agent.best_alternate()

            if accepted is None and alternate is not None and self.accept_alternates:
                accepted = alternate
            if accepted is not None:
                return self._accept_document(study, folder, meta, accepted)

            # No research study obtained -> data/rejected/<wwc_id>
            meta["manual_urls"] = list(dict.fromkeys(
                resolution.blocked_urls
                + meta.get("agent", {}).get("manual_urls", [])
                + [f"https://doi.org/{d}" for d in study.dois]))
            if alternate is not None:  # only reached with accept_alternates=False
                alt = folder / f"alternate{'.pdf' if alternate.kind == 'pdf' else '.html'}"
                alt.write_bytes(alternate.content)
                meta["alternate"] = {"file": alt.name, "source_url": alternate.final_url,
                                     "validation": alternate.validation.to_dict()}
            if resolution.blocked_urls or meta["manual_urls"]:
                reason = "blocked_or_paywalled"
            elif alternate is not None:
                reason = "only_alternate_version"
            else:
                reason = "no_full_text_found"
            return self._reject(folder, meta, reason)
        except Exception as exc:  # transient: drop the partial folder, retry next run
            shutil.rmtree(folder, ignore_errors=True)
            self.log(f"    error: {type(exc).__name__}: {exc}; will retry next run")
            return {**meta, "status": "error", "error": f"{type(exc).__name__}: {exc}"}
        finally:
            self.fetcher.clear_cache()

    # -- folders from earlier runs / scraper versions ----------------------
    def reconcile(self, reparse: bool = False) -> None:
        """Bring existing folders into the current layout, offline.

        * scraped folders without a study document get their manual copy / alternate
          filled in, or are moved to data/rejected/
        * every scraped and rejected folder gets findings.json from its detail.html,
          and scraped folders are moved to the group folder their outcomes call for
        * ``reparse``: rebuild findings.json for every folder, even where it exists
          (after a parser change); no network access
        """
        if self._reconciled and not reparse:
            return
        self._reconciled = True
        self._reparse = reparse
        for folder in sorted(self.raw_dir.glob("*/scraped/*")):
            if folder.is_dir():
                self._reconcile_document(folder)
        for folder in sorted(self.raw_dir.glob("*/scraped/*")):
            if folder.is_dir():
                self._reconcile_group(folder)
        for folder in sorted(self.rejected_dir.glob("*")) if self.rejected_dir.exists() else []:
            if folder.is_dir() and (folder / "detail.html").exists():
                meta = _read_meta(folder)
                if reparse or not (folder / FINDINGS_FILE).exists() or "group" not in meta:
                    meta.setdefault("search_tier", meta.pop("tier", None))
                    self._apply_classification(folder, meta, meta.get("study", {}),
                                               (folder / "detail.html").read_text())
                    self._write_meta(folder, meta)
        self.resolve_paper_conflicts()

    def resolve_paper_conflicts(self) -> list[str]:
        """Move papers whose WWC records disagree on placement into mixed/.

        WWC sometimes keeps several study records for one paper (e.g. reviews under
        different protocols). When the records holding the same document (same bytes)
        sit in different groups, the paper's outcomes carry different tiers, so every
        record is moved to data/raw/mixed/scraped/. Returns the WWC IDs moved.
        """
        by_doc: dict[str, list[Path]] = {}
        for folder in sorted(self.raw_dir.glob("*/scraped/*")):
            doc = study_document(folder) if folder.is_dir() else None
            if doc:
                by_doc.setdefault(_sha256(doc.read_bytes()), []).append(folder)
        moved = []
        for folders in by_doc.values():
            groups = {f.parent.parent.name for f in folders}
            if len(groups) < 2:
                continue
            ids = [f.name for f in folders]
            for folder in folders:
                meta = _read_meta(folder)
                others = [i for i in ids if i != folder.name]
                meta["paper_conflict"] = {
                    "same_document_as": others,
                    "groups": {f.name: f.parent.parent.name for f in folders},
                }
                if folder.parent.parent.name == "mixed":
                    self._write_meta(folder, meta)
                    continue
                old_group = folder.parent.parent.name
                meta.update(group="mixed",
                            placement_basis=f"same paper as WWC {', '.join(others)}, whose "
                                            f"records place it in different groups "
                                            f"({', '.join(sorted(groups))})")
                self._write_meta(folder, meta)
                findings_path = folder / FINDINGS_FILE
                if findings_path.exists():
                    findings = json.loads(findings_path.read_text())
                    findings.update(group="mixed", outcome_group=findings.get("group"),
                                    decision_basis=meta["placement_basis"])
                    findings_path.write_text(json.dumps(findings, indent=2))
                dest = self.scraped_dir("mixed", folder.name)
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.exists():
                    shutil.rmtree(dest)
                shutil.move(str(folder), str(dest))
                moved.append(folder.name)
                self.log(f"  conflicting paper: WWC {folder.name} {old_group} -> mixed "
                         f"(same document as WWC {', '.join(others)})")
        return moved

    def _reconcile_document(self, folder: Path) -> None:
        if study_document(folder):
            return
        meta = _read_meta(folder)
        status = meta.get("status")
        doc = Path(meta.get("document_path") or "")
        alt = next((folder / n for n in ("alternate.pdf", "alternate.html")
                    if (folder / n).exists()), None)
        self.log(f"  reconciling {folder.relative_to(self.raw_dir)} (status: {status})")
        if status in ("already_present", "saved", "saved_alternate") and doc.is_file():
            meta["manual_source"] = str(doc)
            new_status = "manual_download" if status == "already_present" else status
            self._accept(folder, meta, new_status, doc.name, doc.read_bytes())
        elif alt is not None and self.accept_alternates:
            info = meta.pop("alternate", {}) or {}
            meta.update(source_url=info.get("source_url"), validation=info.get("validation"),
                        found_via="resolver/agent")
            content = alt.read_bytes()
            alt.unlink()
            self._accept(folder, meta, "saved_alternate", f"wwc{folder.name}{alt.suffix}",
                         content)
        elif status == "error" or not meta:
            shutil.rmtree(folder)  # incomplete; retried on the next run
        else:
            reason = "only_alternate_version" if alt else (
                "blocked_or_paywalled" if meta.get("manual_urls") else "no_full_text_found")
            self._reject(folder, meta, reason)

    def _reconcile_group(self, folder: Path) -> None:
        meta = _read_meta(folder)
        if (not self._reparse and (folder / FINDINGS_FILE).exists()
                and meta.get("group") == folder.parent.parent.name):
            return
        if not (folder / "detail.html").exists():
            return
        meta.setdefault("search_tier", meta.pop("tier", None))
        group = self._apply_classification(folder, meta, meta.get("study", {}),
                                           (folder / "detail.html").read_text())
        self._write_meta(folder, meta)
        dest = self.scraped_dir(group, folder.name)
        if dest != folder:
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                shutil.rmtree(dest)
            shutil.move(str(folder), str(dest))
            self.log(f"  re-filed WWC {folder.name}: {folder.parent.parent.name} -> {group} "
                     f"(outcomes {meta['tier_counts'] or '-'})")

    # -- manual downloads --------------------------------------------------
    def match_manual(self) -> list[dict]:
        """File every manual download under the WWC page it belongs to.

        For each file in data/raw/<tier>/studies/ that no scraped folder holds yet, its
        WWC study is found in the all-studies search list by, in order:
          1. ERIC record title (files named by ERIC ID, e.g. ED612630.pdf)
          2. the WWC title appearing on the document's opening pages
          3. a near title match confirmed by the WWC citation's author surnames
        and that page is scraped with the manual file as its study document (copied into
        the page's tier/mixed folder; nothing is downloaded).
        """
        claimed = {_sha256(d.read_bytes()) for f in self.raw_dir.glob("*/scraped/*")
                   if (d := study_document(f))}
        pending = [p for p in self.existing.files if _sha256(p.read_bytes()) not in claimed]
        if not pending:
            return []
        page = self.fetcher.get(ALL_STUDIES_URL)
        if not page.ok:
            self.log(f"  could not load the WWC study list ({page.status}); skipping manual match")
            return []
        rows = parse_search_page(page.text)
        row_tokens = [(row, set(significant_tokens(row.title))) for row in rows]
        heads = self.existing._head_index()
        eric_ids = [p.stem.upper() for p in pending if ERIC_ID_RE.fullmatch(p.stem.upper())]
        eric_titles = {r.id: r.title for r in eric_lookup(self.fetcher, eric_ids)}
        self.log(f"\n=== matching {len(pending)} manual downloads to WWC study pages ===")

        results, unmatched = [], []
        for path in pending:
            row, how = self._match_manual_file(path, heads.get(path) or [], row_tokens,
                                               eric_titles.get(path.stem.upper()))
            if row is None:
                unmatched.append(path)
                self.log(f"  no WWC page found for {path.relative_to(self.raw_dir)}")
                continue
            if self.done_folder(row.wwc_id):
                self.log(f"  {path.name} -> WWC {row.wwc_id}, which already has a document")
                continue
            self.log(f"  {path.name} -> WWC {row.wwc_id} ({how})")
            results.append(self.scrape_study(
                row.url, EVIDENCE_TIER_IDS.get(row.evidence_tier_id or ""),
                allow_rejected=True, manual=path))
        if unmatched:
            self.log(f"  {len(unmatched)} manual downloads stay labelled by their folder")
        return results

    def _match_manual_file(self, path: Path, windows: list[set[str]], row_tokens: list,
                           eric_title: Optional[str]):
        if eric_title:
            best = max(((min(title_similarity(eric_title, r.title),
                             title_similarity(r.title, eric_title)), r) for r, _ in row_tokens),
                       key=lambda x: x[0], default=(0.0, None))
            if best[0] >= 0.9:
                return best[1], f"ERIC record title, {best[0]:.2f}"
        if not windows:
            return None, ""
        vocab = set().union(*windows)
        scored = []
        for row, tokens in row_tokens:
            # cheap prefilter: most title words occur somewhere on the first pages
            if tokens and len(tokens & vocab) / len(tokens) >= 0.75:
                scored.append((title_in_windows(row.title, windows), row))
        scored.sort(key=lambda x: -x[0])
        if scored and scored[0][0] >= 0.9:
            return scored[0][1], f"title on opening pages, {scored[0][0]:.2f}"
        head = normalize(" ".join(" ".join(w) for w in windows[:1500]))
        for score, row in scored[:3]:  # near misses: confirm with the authors
            if score < 0.75:
                break
            res = self.fetcher.get(row.url)
            if not res.ok:
                continue
            study = parse_study_page(res.text, row.url, "")
            if study.author_surnames and token_coverage(" ".join(study.author_surnames),
                                                        head) >= 0.5:
                return row, f"title {score:.2f} + authors {', '.join(study.author_surnames[:3])}"
        return None, ""

    # -- tiers -------------------------------------------------------------
    def scrape_tier(self, tier: str, target: int = TARGET_PER_TIER,
                    max_studies: Optional[int] = None) -> list[dict]:
        """Walk the WWC search list for `tier` until `target` studies whose outcomes are
        all `tier` have a document (studies placed in other groups/mixed don't count)."""
        self.log(f"\n=== {tier}: collecting {target} studies with validated full text "
                 f"(LLM check: {'on' if self.use_llm else 'off'}, "
                 f"agent: {'on' if self.use_agent else 'off'}) ===")
        self.reconcile()
        self.match_manual()
        rows = list_tier_studies(self.fetcher, tier)
        self.log(f"  {len(rows)} study reviews listed for {tier}")
        results, have, attempted, skipped = [], 0, 0, 0
        for row in rows:
            if have >= target:
                break
            if self.is_rejected(row.wwc_id) and not self.retry_failed:
                skipped += 1
                continue
            done = self.done_folder(row.wwc_id)
            if done and not self.refresh:
                have += done.parent.parent.name == tier
                continue
            if max_studies is not None and attempted >= max_studies:
                break
            attempted += 1
            meta = self.scrape_study(row.url, tier)
            results.append(meta)
            if meta.get("status") in DONE_STATUSES and meta.get("group") == tier:
                have += 1
        in_folder = sum(1 for f in (self.raw_dir / tier / "scraped").glob("*") if study_document(f))
        self.log(f"  {tier}: {in_folder} studies in {tier}/scraped; {attempted} pages processed "
                 f"this run, {skipped} skipped as previously rejected")
        self.resolve_paper_conflicts()
        write_manifests(self.data_dir)
        return results


# ---------------------------------------------------------------------------
# Manifests
# ---------------------------------------------------------------------------

_MANIFEST_FIELDS = ["wwc_id", "group", "status", "outcome_tiers", "search_tier",
                    "rejection_reason", "folder", "document", "source_url", "title",
                    "citation", "wwc_url", "manual_urls"]


def _manifest_row(folder: Path) -> dict:
    m = _read_meta(folder)
    s = m.get("study", {})
    return {
        "wwc_id": s.get("wwc_id", folder.name), "group": m.get("group", ""),
        "status": m.get("status"),
        "outcome_tiers": " ".join(f"{t}:{n}" for t, n in (m.get("tier_counts") or {}).items()),
        "search_tier": m.get("search_tier") or m.get("tier") or "",
        "rejection_reason": m.get("rejection_reason", ""), "folder": str(folder),
        "document": m.get("document") or "", "source_url": m.get("source_url") or "",
        "title": s.get("title", ""), "citation": s.get("citation", ""),
        "wwc_url": m.get("wwc_url"), "manual_urls": " ".join(m.get("manual_urls", [])),
    }


def write_manifests(data_dir: Path) -> None:
    raw_dir, rejected_dir = data_dir / "raw", data_dir / "rejected"
    scraped = sorted(p for p in raw_dir.glob("*/scraped/*") if p.is_dir())
    rejected = sorted(p for p in rejected_dir.glob("*") if p.is_dir()) \
        if rejected_dir.exists() else []
    outputs = [(raw_dir / "scrape_manifest.csv", [_manifest_row(p) for p in scraped + rejected])]
    if rejected:
        outputs.append((rejected_dir / "rejected_studies.csv",
                        [_manifest_row(p) for p in rejected]))
    for path, rows in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=_MANIFEST_FIELDS)
            writer.writeheader()
            writer.writerows(rows)

    # All studies' findings.json in one file, for outcome-level analysis
    studies = []
    for folder in scraped + rejected:
        path = folder / FINDINGS_FILE
        if path.exists():
            m = _read_meta(folder)
            studies.append({"folder": str(folder), "status": m.get("status"),
                            "document": m.get("document"), **json.loads(path.read_text())})
    (raw_dir / "outcome_ratings.json").write_text(
        json.dumps({"generated_at": _now(), "studies": studies}, indent=2))

    legacy = raw_dir / "needs_manual.csv"  # replaced by data/rejected/rejected_studies.csv
    if legacy.exists():
        legacy.unlink()


# ---------------------------------------------------------------------------
# Functional API
# ---------------------------------------------------------------------------

def scrape_tier(tier: str, data_dir: Path, target: int = TARGET_PER_TIER, **kwargs) -> list[dict]:
    max_studies = kwargs.pop("max_studies", None)
    return Scraper(data_dir, **kwargs).scrape_tier(tier, target, max_studies)


def scrape_all(data_dir: Path, target_per_tier: int = TARGET_PER_TIER,
               **kwargs) -> dict[str, list[dict]]:
    max_studies = kwargs.pop("max_studies", None)
    scraper = Scraper(data_dir, **kwargs)
    return {tier: scraper.scrape_tier(tier, target_per_tier, max_studies) for tier in SEARCH_URLS}


def scrape_studies(wwc_ids: list[str], data_dir: Path, **kwargs) -> list[dict]:
    """Scrape specific WWC study IDs; placement comes from the page's outcome tiers."""
    scraper = Scraper(data_dir, **kwargs)
    scraper.reconcile()
    scraper.match_manual()
    out: list[dict] = []
    for wwc_id in wwc_ids:
        if scraper.is_rejected(wwc_id) and not scraper.retry_failed:
            scraper.log(f"  WWC {wwc_id}: in data/rejected/, skipped (use --retry-failed)")
            continue
        if scraper.done_folder(wwc_id) and not scraper.refresh:
            scraper.log(f"  WWC {wwc_id}: already has a study document, skipped (use --refresh)")
            continue
        search_tier = lookup_tier(scraper.fetcher, wwc_id)  # informational only
        out.append(scraper.scrape_study(f"https://ies.ed.gov/ncee/WWC/Study/{wwc_id}",
                                        search_tier))
    scraper.resolve_paper_conflicts()
    write_manifests(data_dir)
    return out


def reconcile(data_dir: Path, match_manual: bool = False, reparse: bool = False,
              **kwargs) -> None:
    """Re-file existing folders by outcome tiers (offline) and refresh the manifests.

    With ``reparse``, findings.json is rebuilt from every saved detail.html even where
    it exists. With ``match_manual``, also look up the WWC page of every manual download
    and file it accordingly (fetches WWC pages only; no downloads, no LLM calls).
    """
    scraper = Scraper(data_dir, use_llm=False, **kwargs)
    scraper.reconcile(reparse=reparse)
    if match_manual:
        scraper.match_manual()
    scraper.resolve_paper_conflicts()
    write_manifests(data_dir)
