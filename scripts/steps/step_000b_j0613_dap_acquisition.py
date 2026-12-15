#!/usr/bin/env python3
"""
================================================================================
STEP 000b: J0613-0200 RAW DATA ACQUISITION (CSIRO DAP / P456 SEMESTERS)
================================================================================

Acquires real PSR J0613-0200 20-cm PDFB4 fold-mode archives (.rf, PSRFITS) from
the CSIRO Data Access Portal and converts them into the npz dynamic-spectrum
format consumed by step_002/003, so that PSR J0613-0200 can run through the
identical scintillation pipeline as the control pulsar (Gate 3: environmental
independence test, higher Galactic-density sightline).

PROVENANCE:
-----------
No per-pulsar dynamic-spectra collection exists for J0613-0200 (the only such
collections are Walker et al. 2022 for J0437-4715, DOI 10.25919/5f3cd2bc1c213,
and J1603-7202, DOI 10.25919/82f5-mh79). J0613-0200 raw P456 (PPTA project)
observations are instead distributed per observing semester as
"Parkes observations for project P456 semester <CODE>" collections. Each
collection ships a top-level <PROJECT>-<SEMESTER>.log manifest whose link
targets map raw/<file> to /pulsar/<BACKEND>/<PSR>/<file>, plus md5 checksums.

Selected product: raw/t*.rf with link target /pulsar/DFB_*/J0613-0200/*.rf.
Header verification on collection 22473 (2016OCTS) confirms these are
PDFB4 / H-OH / 1369 MHz / 256 MHz / 1024-channel fold-mode archives — the
same receiver/back-end band as the J0437-4715 and J1603-7202 Walker et al.
dynamic spectra. CASPSR p_*.rf entries (different band) and _R receiver-cal
*.cf entries are excluded.

PIPELINE:
---------
Phase 1 (catalog): for each DR2-era semester DOI, resolve the collection,
fetch the /data file index, download the semester .log, parse J0613-0200
DFB entries, and join to file IDs -> data/raw/j0613/metadata/j0613_dap_catalog.json

Phase 2 (acquire): for each catalog entry, stream-download the .rf through
/collections/{id}/data/{fileId}, verify byte size and MD5, convert to npz via
step_001.parse_psrfits_dynspec (SUBINT DATA -> time x freq intensity), and
write data/processed/j0613/<stem>.npz. Raw .rf are deleted after conversion
unless --keep-raw (each ~265 MB; npz + SHA-256 + catalog preserve full
provenance and re-fetchability).

Usage:
    python step_000b_j0613_dap_acquisition.py catalog [--semesters S1,S2,...]
    python step_000b_j0613_dap_acquisition.py acquire [--max-epochs N] [--per-semester K] [--keep-raw]

AUTHOR: TEP Analysis Framework
VERSION: 0.1
================================================================================
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.request
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.steps.step_001_parse_dynspec import parse_psrfits_dynspec
from scripts.utils.json_numpy import NpEncoder
from scripts.utils.logger import set_step_logger, print_status

import numpy as np

RAW_DIR_J0613 = PROJECT_ROOT / "data" / "raw" / "j0613"
META_DIR = RAW_DIR_J0613 / "metadata"
PROC_DIR_J0613 = PROJECT_ROOT / "data" / "processed" / "j0613"
CATALOG_PATH = META_DIR / "j0613_dap_catalog.json"
AUDIT_PATH = META_DIR / "j0613_acquisition_audit.json"
DAP_API_BASE = "https://data.csiro.au/dap/ws/v2/collections"
USER_AGENT = "TEP-J0437-Data-Ingestion/1.0"
DOWNLOAD_TIMEOUT_S = 600

# P456 (PPTA) semester collections overlapping the DR2 span (2005-2016).
# Resolved via DataCite prefix 10.25919, query titles.title:"project P456".
# Semesters 2007/2009/2011/2013 and APRS 2014-2015 are not published on DAP.
SEMESTER_DOIS = {
    "2005APRS_01": "10.25919/wpx7-6r42",
    "2006APRS_01": "10.25919/a29k-dn02",
    "2006APRS_02": "10.25919/rbbn-9g10",
    "2008APRS_01": "10.25919/eg48-sz07",
    "2008APRS_02": "10.25919/3mya-1921",
    "2008OCTS_01": "10.25919/b6ae-xe61",
    "2008OCTS_02": "10.25919/pq0r-ck54",
    "2010APRS_01": "10.25919/a03s-vw93",
    "2012APRS_01": "10.25919/yk57-7z53",
    "2014OCTS": "10.25919/5c36da5966cd7",
    "2015OCTS": "10.25919/5c36db8d6e201",
    "2016APRS": "10.25919/5c36dc64b040a",
    "2016OCTS": "10.25919/5bb0fd06ed2d9",
}

LOG_LINE_RE = re.compile(r"^(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+([0-9a-f]{32})")


def log_message(message: str, level: str = "INFO") -> None:
    print_status(message, level)


def fetch_json(url: str, timeout: int = 300) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def fetch_bytes(url: str, timeout: int = 300) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def resolve_doi_to_data_endpoint(doi: str) -> tuple:
    metadata = fetch_json(f"{DAP_API_BASE}/{doi}.json")
    data_endpoint = metadata.get("data")
    collection_id = metadata.get("dataCollectionId")
    if not data_endpoint or collection_id is None:
        raise RuntimeError(f"CSIRO DAP metadata for DOI {doi} did not expose a data endpoint.")
    return int(collection_id), str(data_endpoint)


def parse_semester_log(log_text: str) -> list:
    """Extract J0613-0200 DFB raw .rf entries from a semester collection log."""
    entries = []
    for line in log_text.splitlines():
        m = LOG_LINE_RE.match(line.strip())
        if not m:
            continue
        obs_date, local_path, link_target, size_kb, project, semester, md5 = m.groups()
        if "/J0613-0200/" not in link_target:
            continue
        if not link_target.endswith(".rf"):
            continue
        if not link_target.startswith("/pulsar/DFB"):
            continue
        backend = link_target.split("/")[2]
        entries.append(
            {
                "obs_date": obs_date,
                "local_path": local_path,
                "link_target": link_target,
                "backend": backend,
                "size_kb": int(size_kb) if size_kb.isdigit() else None,
                "project": project,
                "semester_code": semester,
                "md5": md5,
            }
        )
    return entries


def build_catalog(semesters: list) -> dict:
    catalog = {
        "generated": datetime.now().isoformat(),
        "pulsar": "J0613-0200",
        "filter": "link_target /pulsar/DFB*/J0613-0200/*.rf (PDFB4 20cm fold archives; CASPSR p_* and _R *.cf excluded)",
        "semesters": {},
        "files": [],
    }
    for sem in semesters:
        doi = SEMESTER_DOIS[sem]
        log_message(f"Resolving {sem} ({doi})...", "INFO")
        collection_id, data_endpoint = resolve_doi_to_data_endpoint(doi)
        log_message(f"  collection {collection_id}; fetching file index...", "INFO")
        index = fetch_json(data_endpoint)
        index_files = index.get("file") or []
        by_name = {f.get("filename"): f for f in index_files}
        log_entry = next(
            (f for f in index_files if f.get("filename", "").endswith(".log")), None
        )
        if log_entry is None:
            log_message(f"  WARNING: no .log manifest in collection {collection_id}; skipped", "WARNING")
            catalog["semesters"][sem] = {
                "doi": doi, "collection_id": collection_id, "n_index_files": len(index_files),
                "status": "no_log",
            }
            continue
        log_url = (log_entry.get("link") or {}).get("href")
        log_text = fetch_bytes(log_url).decode("utf-8", "replace")
        log_message(f"  log fetched ({len(log_text)} bytes); parsing J0613-0200 DFB entries...", "INFO")
        parsed = parse_semester_log(log_text)
        for e in parsed:
            fname = e["local_path"]
            idx = by_name.get(fname)
            entry = dict(e)
            entry["semester"] = sem
            entry["collection_doi"] = doi
            entry["collection_id"] = collection_id
            if idx is not None:
                entry["file_id"] = idx.get("id")
                entry["file_size_bytes"] = idx.get("fileSize")
                entry["api_url"] = f"{DAP_API_BASE}/{collection_id}/data/{idx.get('id')}"
            else:
                entry["file_id"] = None
                entry["status"] = "not_in_index"
            catalog["files"].append(entry)
        catalog["semesters"][sem] = {
            "doi": doi,
            "collection_id": collection_id,
            "n_index_files": len(index_files),
            "j0613_dfb_rf": len(parsed),
            "status": "ok",
        }
        log_message(f"  {sem}: {len(parsed)} J0613-0200 DFB .rf observations", "DATA")

    META_DIR.mkdir(parents=True, exist_ok=True)
    with open(CATALOG_PATH, "w") as handle:
        json.dump(catalog, handle, indent=2, cls=NpEncoder)
    total = sum(1 for f in catalog["files"] if f.get("file_id"))
    log_message(
        f"Catalog written: {CATALOG_PATH} ({total} resolvable files across {len(semesters)} semesters)",
        "SUCCESS",
    )
    return catalog


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def download_file(url: str, out: Path) -> int:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=DOWNLOAD_TIMEOUT_S) as response:
        out.parent.mkdir(parents=True, exist_ok=True)
        written = 0
        with open(out, "wb") as fh:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
                written += len(chunk)
    return written


def acquire_one(e: dict, keep_raw: bool) -> dict:
    stem = Path(e["local_path"]).stem
    raw_path = RAW_DIR_J0613 / f"{stem}.rf"
    npz_path = PROC_DIR_J0613 / f"{stem}.npz"
    record = {
        "file": e["local_path"],
        "semester": e["semester"],
        "collection_id": e["collection_id"],
        "file_id": e["file_id"],
        "api_url": e["api_url"],
        "expected_md5": e["md5"],
    }
    if npz_path.exists():
        record["status"] = "already_processed"
        return record
    try:
        log_message(
            f"{stem}.rf ({e['semester']}) "
            f"~{(e.get('file_size_bytes') or 0) / (1024**2):.0f} MB ...",
            "INFO",
        )
        nbytes = download_file(e["api_url"], raw_path)
        if e.get("file_size_bytes") and nbytes != e["file_size_bytes"]:
            raise RuntimeError(f"size mismatch: {nbytes} != {e['file_size_bytes']}")
        record["downloaded_bytes"] = nbytes
        got_md5 = md5_of(raw_path)
        record["observed_md5"] = got_md5
        if got_md5 != e["md5"]:
            raw_path.unlink(missing_ok=True)
            raise RuntimeError(f"md5 mismatch: {got_md5} != {e['md5']}")
        record["sha256"] = sha256_of(raw_path)

        excl: list = []
        result = parse_psrfits_dynspec(raw_path, exclusion_log=excl)
        if result is None:
            reason = excl[-1].get("reason", "unknown") if excl else "unknown"
            record["status"] = f"parse_failed: {reason}"
            record["raw"] = str(raw_path.relative_to(PROJECT_ROOT))
            log_message(f"  {stem}: PARSE FAILED (raw retained): {reason}", "WARNING")
            return record
        result["filename"] = raw_path.name
        np.savez_compressed(npz_path, **result)
        record["npz"] = str(npz_path.relative_to(PROJECT_ROOT))
        record["n_time"] = result["n_time"]
        record["n_freq"] = result["n_freq"]
        record["mjd_start"] = result["mjd_start"]
        record["status"] = "converted"
        if keep_raw:
            record["raw"] = str(raw_path.relative_to(PROJECT_ROOT))
        else:
            raw_path.unlink(missing_ok=True)
        log_message(
            f"  {stem}: OK -> {npz_path.name} ({result['n_time']}x{result['n_freq']}, MJD {result['mjd_start']:.1f})",
            "SUCCESS",
        )
    except Exception as exc:
        record["status"] = f"error: {exc}"
        raw_path.unlink(missing_ok=True)
        log_message(f"  {stem}: ERROR: {exc}", "ERROR")
    return record


def acquire(catalog: dict, max_epochs: int, per_semester: int, keep_raw: bool, workers: int) -> dict:
    from concurrent.futures import ThreadPoolExecutor, as_completed

    PROC_DIR_J0613.mkdir(parents=True, exist_ok=True)
    META_DIR.mkdir(parents=True, exist_ok=True)

    audit = {
        "generated": datetime.now().isoformat(),
        "pulsar": "J0613-0200",
        "records": [],
    }

    # Selection: take up to per_semester entries per semester, up to max_epochs total
    selected = []
    per_sem_count = {}
    for e in catalog["files"]:
        if not e.get("file_id"):
            continue
        sem = e["semester"]
        if per_semester and per_sem_count.get(sem, 0) >= per_semester:
            continue
        per_sem_count[sem] = per_sem_count.get(sem, 0) + 1
        selected.append(e)
        if max_epochs and len(selected) >= max_epochs:
            break

    log_message(
        f"Acquiring {len(selected)} J0613-0200 epochs "
        f"({len(per_sem_count)} semesters, {workers} parallel streams)", "TITLE",
    )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(acquire_one, e, keep_raw): e for e in selected}
        done = 0
        for fut in as_completed(futures):
            record = fut.result()
            audit["records"].append(record)
            done += 1
            if done % 10 == 0 or done == len(selected):
                log_message(f"Progress: {done}/{len(selected)} epochs", "INFO")

    with open(AUDIT_PATH, "w") as handle:
        json.dump(audit, handle, indent=2, cls=NpEncoder)
    ok = sum(1 for r in audit["records"] if r["status"] in ("converted", "already_processed"))
    log_message(
        f"Acquisition complete: {ok}/{len(selected)} epochs converted -> {PROC_DIR_J0613}",
        "SUCCESS" if ok else "ERROR",
    )
    log_message(f"Audit written: {AUDIT_PATH}", "INFO")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Acquire PSR J0613-0200 P456 raw archives from CSIRO DAP"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_cat = sub.add_parser("catalog", help="Build the J0613 DAP catalog")
    p_cat.add_argument(
        "--semesters", type=str, default=None,
        help="Comma-separated subset of semester codes",
    )
    p_acq = sub.add_parser("acquire", help="Download and convert J0613 .rf files")
    p_acq.add_argument("--max-epochs", type=int, default=0)
    p_acq.add_argument("--per-semester", type=int, default=0)
    p_acq.add_argument("--keep-raw", action="store_true")
    p_acq.add_argument("--workers", type=int, default=6)
    p_acq.add_argument("--catalog", type=str, default=str(CATALOG_PATH))
    args = parser.parse_args()

    if args.cmd == "catalog":
        semesters = (
            [s.strip() for s in args.semesters.split(",") if s.strip()]
            if args.semesters
            else list(SEMESTER_DOIS)
        )
        unknown = [s for s in semesters if s not in SEMESTER_DOIS]
        if unknown:
            raise SystemExit(f"Unknown semesters: {unknown}")
        build_catalog(semesters)
    else:
        catalog_path = Path(args.catalog)
        if not catalog_path.exists():
            raise SystemExit(f"Catalog not found: {catalog_path}. Run 'catalog' first.")
        with open(catalog_path) as handle:
            catalog = json.load(handle)
        acquire(catalog, args.max_epochs, args.per_semester, args.keep_raw, args.workers)


if __name__ == "__main__":
    main()
