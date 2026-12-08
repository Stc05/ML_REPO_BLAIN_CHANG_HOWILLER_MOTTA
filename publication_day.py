"""Module 1 (Steven): rebuild each CVE as it was on publication day, so no feature comes from the future.

Why: the NVD files in data/raw/ are today's version of each record. 52,205 of the 53,113 training CVEs
were edited after publication, sometimes after being exploited. We replay the NVD change history of each
CVE and keep only the changes made before `published + CUTOFF_DAYS`.

Usage in any notebook (after running notebooks/01_data.ipynb once):
    from publication_day import load_train_pubday, FEATURES, make_preprocessor
    train = load_train_pubday()
    pipe = Pipeline([("prep", make_preprocessor()), ("model", LogisticRegression(max_iter=1000))])
    cross_val_score(pipe, train[FEATURES], train["exploited"], groups=train["week"], cv=make_cv(), scoring=METRIC)
"""
import gzip
import json
import lzma
import math
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import RAW, SNAPSHOT, TEST_END, TRAIN_START, YEARS, build_table, load_test, load_train

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "data" / "raw" / "nvd_history"                  # raw API pages, frozen and committed like data/raw
OUT = ROOT / "data" / "processed" / "publication_day.csv.gz"   # frozen result (committed)

# Same rule as the EPSS benchmark (module 4): what was known on the day after publication.
CUTOFF_DAYS = 1

# ---------------------------------------------------------------- features shared by every model
CATEGORICAL = ["cwe", "assigner", "AV", "AC", "PR", "UI", "S", "C", "I", "A"]
NUMERIC = ["cvss_any", "desc_len"]
BINARY = ["has_nvd_score"]
FEATURES = CATEGORICAL + NUMERIC + BINARY      # the text model also uses "description"


def make_preprocessor(min_frequency=20):
    """Encoders fitted inside the pipeline, so on the training folds only.
    Missing values are a category of their own (they are not missing at random)."""
    cat = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_frequency)),
    ])
    num = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer([("cat", cat, CATEGORICAL), ("num", num, NUMERIC), ("bin", "passthrough", BINARY)])


def to_dense(Z):
    """For models that need a dense matrix (HistGradientBoosting): FunctionTransformer(to_dense).
    Defined here, not in a notebook, so fitted pipelines can be pickled."""
    return Z.toarray() if hasattr(Z, "toarray") else Z


# ---------------------------------------------------------------- download the NVD change history
API = "https://services.nvd.nist.gov/rest/json/cvehistory/2.0"
PAGE = 5000            # API maximum
CHUNK_DAYS = 100       # API maximum is 120 days per request
COLS = ["cve", "created", "change_id", "event", "type", "action", "old", "new"]


def _get(params, api_key=None):
    url = API + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"apiKey": api_key} if api_key else {})
    for attempt in range(10):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            reason = e.headers.get("message", "")      # the NVD explains its errors in this header
            if "apikey" in reason.lower():
                raise RuntimeError("NVD refused the API key (NVD_API_KEY). Fix it, or remove it "
                                   "and restart the kernel to download without a key.") from e
            # 520-524 = Cloudflare (in front of the NVD) gave up waiting for the server: temporary
            if e.code not in (403, 408, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524):
                raise RuntimeError(f"NVD error {e.code}: {reason or e.reason}") from e
        except (urllib.error.URLError, TimeoutError):
            pass
        print(f"  request failed, retry {attempt + 1}/10 in 60 s")
        time.sleep(60)
    raise RuntimeError("NVD API unreachable, run download_history() again later (it resumes)")


def _keep(detail_type):
    t = (detail_type or "").upper()
    return "CVSS" in t or "CWE" in t or "DESCRIPTION" in t


def peek(start="2023-03-01", api_key=None):
    """Print a few raw history entries, to check the format before the long download."""
    s = pd.Timestamp(start)
    data = _get({"changeStartDate": f"{s:%Y-%m-%dT%H:%M:%S}.000",
                 "changeEndDate": f"{s + pd.Timedelta(hours=6):%Y-%m-%dT%H:%M:%S}.000",
                 "resultsPerPage": 20}, api_key or os.environ.get("NVD_API_KEY"))
    print("total changes in these 6 hours:", data.get("totalResults"))
    for ch in data.get("cveChanges", [])[:20]:
        c = ch["change"]
        print(c["cveId"], "|", c.get("eventName"), "|", c.get("created"))
        for d in c.get("details", []):
            if _keep(d.get("type")):
                print("    ", d.get("action"), "|", d.get("type"), "|",
                      str(d.get("oldValue"))[:60], "->", str(d.get("newValue"))[:90])


def download_history(start="2021-12-01", end=SNAPSHOT, api_key=None):
    """Download every change between start and end, by 100-day chunks and pages of 5000.
    Each page is saved in data/raw/nvd_history/, so an interrupted run resumes where it stopped
    (and once the folder is committed, nobody else has to download it).
    Without an API key the NVD allows 5 requests per 30 s, so we wait 6.5 s between pages."""
    api_key = api_key or os.environ.get("NVD_API_KEY")
    pause = 0.7 if api_key else 6.5
    CACHE.mkdir(parents=True, exist_ok=True)
    s = pd.Timestamp(start)
    while s < end:
        e = min(s + pd.Timedelta(days=CHUNK_DAYS), end)
        idx, total = 0, 1
        while idx < total:
            f = CACHE / f"{s:%Y-%m-%d}_{idx:07d}.json.gz"
            if f.exists():
                with gzip.open(f, "rt") as fh:
                    total = json.load(fh)["total"]
            else:
                data = _get({"changeStartDate": f"{s:%Y-%m-%dT%H:%M:%S}.000",
                             "changeEndDate": f"{e:%Y-%m-%dT%H:%M:%S}.000",
                             "startIndex": idx, "resultsPerPage": PAGE}, api_key)
                total = data["totalResults"]
                rows = [[c["cveId"], c["created"], c.get("cveChangeId"), c.get("eventName"),
                         d.get("type"), d.get("action"), d.get("oldValue"), d.get("newValue")]
                        for ch in data.get("cveChanges", []) for c in [ch["change"]]
                        for d in c.get("details", []) if _keep(d.get("type"))]
                with gzip.open(f, "wt") as fh:
                    json.dump({"total": total, "rows": rows}, fh)
                print(f"{s:%Y-%m-%d} -> {e:%Y-%m-%d}: page {idx // PAGE + 1}/{math.ceil(total / PAGE)}")
                time.sleep(pause)
            idx += PAGE
        s = e
    print("download complete")


def load_events():
    """All downloaded changes (CVSS, CWE and description only), one row per changed field."""
    rows = []
    for f in sorted(CACHE.glob("*.json.gz")):
        with gzip.open(f, "rt") as fh:
            rows += json.load(fh)["rows"]
    ev = pd.DataFrame(rows, columns=COLS).drop_duplicates()   # chunk borders can repeat a change
    ev["created"] = pd.to_datetime(ev["created"], utc=True, format="ISO8601").dt.tz_localize(None)
    return ev


# ---------------------------------------------------------------- parse the history values
METRICS = ["AV", "AC", "PR", "UI", "S", "C", "I", "A"]
LABELS = {   # same category names as the NVD files used in common.py
    "AV": {"N": "NETWORK", "A": "ADJACENT_NETWORK", "L": "LOCAL", "P": "PHYSICAL"},
    "AC": {"L": "LOW", "H": "HIGH"},
    "PR": {"N": "NONE", "L": "LOW", "H": "HIGH"},
    "UI": {"N": "NONE", "R": "REQUIRED"},
    "S": {"U": "UNCHANGED", "C": "CHANGED"},
    "C": {"N": "NONE", "L": "LOW", "H": "HIGH"},
    "I": {"N": "NONE", "L": "LOW", "H": "HIGH"},
    "A": {"N": "NONE", "L": "LOW", "H": "HIGH"},
}


def _is_nist(source):
    return source.upper().startswith("NIST")


# Until 2024 every history value starts with its source ("NIST AV:N/..."). From 2025 the NVD dropped
# this prefix, so a value without prefix is attributed by the event: these events are NVD analyses,
# all the others ("New CVE Received", "CVE Modified"...) come from the CNA that published the CVE.
NVD_EVENTS = {"Initial Analysis", "Reanalysis", "Modified Analysis"}


def _group(prefix, event):
    if prefix:
        return "NVD" if _is_nist(prefix) else prefix
    return "NVD" if event in NVD_EVENTS else "CNA"


def _parse_vector(value):
    """'NIST AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H' -> ('NIST', {'AV': 'N', ...}).
    Returns None for anything that is not a complete CVSS v3 vector (v2 and v4 are ignored)."""
    if not isinstance(value, str):
        return None
    m = re.search(r"(CVSS:3\.[01]/)?AV:[NALP]", value)
    if not m:
        return None
    parts = dict(re.findall(r"\b(AV|AC|PR|UI|S|C|I|A):([A-Z])", value[m.start():]))
    if any(parts.get(k) not in LABELS[k] for k in METRICS):
        return None
    return value[:m.start()].strip(), parts


def _parse_cwes(value):
    """'NIST CWE-787' -> [('NIST', 'CWE-787')]"""
    if not isinstance(value, str):
        return []
    found = list(re.finditer(r"NVD-CWE-\w+|CWE-\d+", value))
    source = value[:found[0].start()].strip() if found else ""
    return [(source, m.group(0)) for m in found]


def _roundup(x):
    i = round(x * 100000)
    return i / 100000.0 if i % 10000 == 0 else (math.floor(i / 10000) + 1) / 10.0


def cvss3_score(p):
    """CVSS v3.1 base score from the 8 metrics (official formula, specification section 7)."""
    changed = p["S"] == "C"
    av = {"N": .85, "A": .62, "L": .55, "P": .2}[p["AV"]]
    ac = {"L": .77, "H": .44}[p["AC"]]
    pr = {"N": .85, "L": .68 if changed else .62, "H": .5 if changed else .27}[p["PR"]]
    ui = {"N": .85, "R": .62}[p["UI"]]
    cia = {"H": .56, "L": .22, "N": 0}
    iss = 1 - (1 - cia[p["C"]]) * (1 - cia[p["I"]]) * (1 - cia[p["A"]])
    impact = 7.52 * (iss - .029) - 3.25 * (iss - .02) ** 15 if changed else 6.42 * iss
    if impact <= 0:
        return 0.0
    expl = 8.22 * av * ac * pr * ui
    return _roundup(min(1.08 * (impact + expl), 10) if changed else min(impact + expl, 10))


# ---------------------------------------------------------------- replay the history
def _replay(events, cutoff):
    """Apply the changes of one CVE in time order, stopping at the cutoff (None = apply all).
    Returns the NVD and CNA vectors / CWEs separately."""
    vectors, cwes, desc, last = {}, {}, None, pd.NaT
    has_initial = bool((events["event"] == "New CVE Received").any())
    for e in events.itertuples(index=False):
        if cutoff is not None and e.created > cutoff:
            break
        t = str(e.type).upper()
        if "CVSS" in t:
            for value, add in ((e.old, False), (e.new, True)):     # Changed = remove old + add new
                v = _parse_vector(value)
                if v is not None:
                    key = (t, _group(v[0], e.event))
                    if add:
                        vectors[key] = v[1]
                    else:
                        vectors.pop(key, None)
        elif "CWE" in t:
            for value, add in ((e.old, False), (e.new, True)):
                for source, cwe in _parse_cwes(value):
                    key = (_group(source, e.event), cwe)
                    if add:
                        cwes[key] = True
                    else:
                        cwes.pop(key, None)
        elif t == "DESCRIPTION":          # not "Evaluator Description" (an NVD note, not the CVE text)
            if isinstance(e.new, str) and e.new:
                desc = e.new
        else:
            continue
        last = e.created

    # Before late 2023 the history has no initial text, but every later edit is logged with the old text.
    # So the text known at the cutoff is the old text of the first edit made after the cutoff.
    # (Exploited CVEs are edited much more often, mostly once they are in KEV: today's text would leak.)
    desc_from = "history" if desc is not None else None
    if desc is None and cutoff is not None:
        later = events[(events["created"] > cutoff) & (events["type"].astype(str).str.upper() == "DESCRIPTION")]
        old = later["old"].iloc[0] if len(later) else None
        if isinstance(old, str) and old:
            desc, desc_from = old, "old text of the first later edit"
        elif len(later):
            desc_from = "today's record (first later edit has no old text)"

    items = sorted(vectors.items(), key=lambda kv: "3.1" not in kv[0][0])   # prefer v3.1 over v3.0
    real_cwes = [(g, c) for g, c in cwes if c.startswith("CWE-")]
    return {
        "nvd_vec": next((v for (t, g), v in items if g == "NVD"), None),
        "cna_vec": next((v for (t, g), v in items if g != "NVD"), None),
        "nvd_cwe": next((c for g, c in real_cwes if g == "NVD"), None),
        "cna_cwe": next((c for g, c in real_cwes if g != "NVD"), None),
        "description": desc, "description_from": desc_from, "last_change_used": last, "has_initial": has_initial,
    }


def load_cna_today():
    """What the CNA (the organisation that published the CVE) gives in today's record:
    its own CVSS v3 vector and CWE. NVD's values and the ones added later by CISA (ADP) are ignored."""
    rows = []
    for y in YEARS:
        for c in json.load(lzma.open(RAW / f"CVE-{y}.json.xz"))["cve_items"]:
            cna = c.get("sourceIdentifier")
            metrics = c.get("metrics", {})
            vec = next((_parse_vector(m["cvssData"].get("vectorString"))
                        for k in ("cvssMetricV31", "cvssMetricV30") for m in metrics.get(k, [])
                        if m.get("source") == cna), None)
            cwe = next((d["value"] for w in c.get("weaknesses", []) if w.get("source") == cna
                        for d in w.get("description", []) if d.get("value", "").startswith("CWE-")), None)
            rows.append((c["id"], vec[1] if vec else None, cwe))
    return pd.DataFrame(rows, columns=["cve", "cna_vec_today", "cna_cwe_today"]).set_index("cve")


def reconstruct(cves, events, cutoff_days=CUTOFF_DAYS, cna_today=None):
    """cves: DataFrame with columns cve and published. cutoff_days=None replays everything (= today).

    NVD values always come from the history (all NVD analyses are logged since 2021).
    CNA values come from the history when it has the "New CVE Received" event (from late 2023).
    Before that the NVD did not log what the CNA sent on publication day, so we take the CNA's
    values from today's record (cna_today), assuming the CNA did not change them (checked in the notebook)."""
    published = cves.set_index("cve")["published"]
    ev = events[events["cve"].isin(published.index)].sort_values(["cve", "created"], kind="stable")
    groups = dict(tuple(ev.groupby("cve", sort=False)))
    empty = ev.head(0)
    rows = []
    for cve, pub in published.items():
        cutoff = None if cutoff_days is None else pub + pd.Timedelta(days=cutoff_days)
        r = _replay(groups.get(cve, empty), cutoff)
        cna_from = "history"
        if not r["has_initial"] and cna_today is not None and cve in cna_today.index:
            r["cna_vec"], r["cna_cwe"] = cna_today.loc[cve, ["cna_vec_today", "cna_cwe_today"]]
            cna_from = "today's record"
        nvd, cna = r["nvd_vec"], r["cna_vec"]
        best = nvd or cna
        row = {"cve": cve, "cutoff": cutoff if cutoff is not None else pd.NaT,
               "last_change_used": r["last_change_used"], "cna_values_from": cna_from,
               "cvss_nvd": cvss3_score(nvd) if nvd else np.nan,
               "cvss_cna": cvss3_score(cna) if cna else np.nan,
               "cvss_any": cvss3_score(best) if best else np.nan,
               "cvss_source": "nvd" if nvd else ("cna" if cna else None),
               "cwe": r["nvd_cwe"] or r["cna_cwe"], "description": r["description"],
               "description_from": r["description_from"]}
        row.update({k: LABELS[k][best[k]] if best else None for k in METRICS})
        rows.append(row)
    return pd.DataFrame(rows)


def save(rec):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rec.to_csv(OUT, index=False, compression="gzip")
    print("saved", OUT.relative_to(ROOT), len(rec), "CVEs")


def build_publication_day_table(cutoff_days=CUTOFF_DAYS):
    """Whole module 1 in one call: reconstruct every CVE of the train and test periods and save it."""
    table = build_table()
    cves = table[(table["published"] >= TRAIN_START) & (table["published"] < TEST_END)]
    events = load_events()
    if not events["type"].str.upper().str.contains("CVSS").any():
        raise RuntimeError("No CVSS change found: run peek() and check the format of the history.")
    rec = reconstruct(cves[["cve", "published"]], events, cutoff_days, cna_today=load_cna_today())
    save(rec)
    return rec


# ---------------------------------------------------------------- loaders for the other modules
RECON = ["cvss_nvd", "cvss_any", "cvss_source", "cwe", "description"] + METRICS


def load_saved():
    if not OUT.exists():
        raise FileNotFoundError(f"{OUT} is missing: run notebooks/01_data.ipynb first")
    return pd.read_csv(OUT, parse_dates=["cutoff", "last_change_used"], low_memory=False)


def _apply(df, rec=None):
    """Replace today's values by the rebuilt ones (rec = output of reconstruct, default: the saved file)."""
    rec = load_saved() if rec is None else rec
    df = df.merge(rec, on="cve", how="left", suffixes=("_today", ""))
    # no edit at all after the cutoff: today's text is the publication-day text
    df["description_from"] = df["description_from"].fillna("today's record (never edited after the cutoff)")
    df["description"] = df["description"].fillna(df["description_today"])
    df = df.drop(columns=[c + "_today" for c in RECON])
    df["desc_len"] = df["description"].str.split().str.len()
    df["has_nvd_score"] = df["cvss_nvd"].notna().astype(int)
    return df


def load_train_pubday():
    """load_train() with every field as it was on publication day."""
    return _apply(load_train())


def load_test_pubday():
    """load_test() with every field as it was on publication day. Week 4 only."""
    return _apply(load_test())
