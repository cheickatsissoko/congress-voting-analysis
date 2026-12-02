"""Download public Voteview files, cache them, and record provenance."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen

import pandas as pd

BASE = "https://voteview.com/static/data/out"
PREFIX = {"House": "H", "Senate": "S"}


def fetch(kind, congress, chamber, directory, refresh=False):
    """Reuse an intact cache; --refresh explicitly fetches an updated snapshot."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    filename = f"{PREFIX[chamber]}{congress:03d}_{kind}.csv"
    path = directory / filename
    receipt = path.with_suffix(".json")
    url = f"{BASE}/{kind}/{filename}"
    if path.exists() and receipt.exists() and not refresh:
        meta = json.loads(receipt.read_text())
        if hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
            raise ValueError(f"Cache checksum mismatch: {path}. Use --refresh.")
        return meta
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers={"User-Agent": "congress-svd-research/0.1"}), timeout=90) as response:
                payload = response.read()
            if not payload.startswith(b"congress,"):
                raise ValueError(f"Expected a Voteview CSV at {url}")
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    temporary = path.with_suffix(".part")
    temporary.write_bytes(payload)
    temporary.replace(path)
    meta = {"file": filename, "url": url, "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat()}
    receipt.write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def download(congresses, chambers, directory, refresh=False):
    jobs = [(kind, c, h) for h in chambers for c in congresses
            for kind in ("votes", "members", "rollcalls")]
    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(lambda args: fetch(*args, directory, refresh), jobs))
    return sorted(records, key=lambda x: x["file"])


def read_tables(congress, chamber, directory):
    tables = {}
    presidential_ids = set()
    required = {"votes": {"congress", "chamber", "icpsr", "rollnumber", "cast_code"},
                "members": {"congress", "chamber", "icpsr", "party_code", "bioname", "nominate_dim1"},
                "rollcalls": {"congress", "chamber", "rollnumber", "date"}}
    for kind in required:
        path = Path(directory) / f"{PREFIX[chamber]}{congress:03d}_{kind}.csv"
        df = pd.read_csv(path)
        if not required[kind].issubset(df.columns):
            raise ValueError(f"Missing required columns in {path}")
        if kind == "members":
            presidential_ids = set(df.loc[df.chamber == "President", "icpsr"])
        df = df.loc[(df.congress == congress) & (df.chamber == chamber)].copy()
        if df.empty:
            raise ValueError(f"No {chamber} observations in {path}")
        key = ["icpsr", "rollnumber"] if kind == "votes" else ["icpsr"] if kind == "members" else ["rollnumber"]
        if kind != "votes" and df.duplicated(key).any():
            raise ValueError(f"Duplicate {key} in {path}; resolve before analysis")
        tables[kind] = df
    # Presidential positions are appended to chamber files but are not votes
    # cast by legislators. Some exports duplicate these presidential positions.
    presidential = tables["votes"].icpsr.isin(presidential_ids)
    tables["presidential_records_excluded"] = int(presidential.sum())
    tables["votes"] = tables["votes"].loc[~presidential].copy()
    if tables["votes"].duplicated(["icpsr", "rollnumber"]).any():
        raise ValueError("Duplicate legislator/roll-call records; resolve before analysis")
    if not tables["votes"].cast_code.isin(range(10)).all():
        raise ValueError("Unexpected cast_code")
    if not set(tables["votes"].icpsr).issubset(set(tables["members"].icpsr)):
        raise ValueError("Votes reference unknown members")
    if not set(tables["votes"].rollnumber).issubset(set(tables["rollcalls"].rollnumber)):
        raise ValueError("Votes reference unknown roll calls")
    return tables
