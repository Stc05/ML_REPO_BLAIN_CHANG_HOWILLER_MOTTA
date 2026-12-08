"""Shared conventions for the project. Everyone imports from here; nobody redefines data, split, CV or metric.

Usage in any notebook:
    from common import load_train, make_cv, METRIC
    train = load_train()
    X, y, groups = train.drop(columns="exploited"), train["exploited"].astype(int), train["week"]
    cross_val_score(pipe, X, y, groups=groups, cv=make_cv(), scoring=METRIC)
"""
import json
import lzma
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

# ---------------------------------------------------------------- conventions (do not change alone)
RAW = Path(__file__).resolve().parent / "data" / "raw"
YEARS = range(2019, 2027)
SNAPSHOT = pd.Timestamp("2026-11-17")      # KEV entries added after this date are ignored -> stable labels
LABEL_WINDOW_DAYS = 365                     # exploited = added to KEV at most 365 days after publication
TRAIN_START, TRAIN_END = "2022-01-01", "2024-01-01"            # train: 2022-2023
TEST_START, TEST_END = "2024-01-01", str((SNAPSHOT - pd.Timedelta(days=LABEL_WINDOW_DAYS)).date())
METRIC = "average_precision"
SEED = 0
LEAKY_COLUMNS = ["n_refs", "has_exploit_ref", "status", "kev_date", "lag_days"]   # never use as features

KEV_URL = "https://raw.githubusercontent.com/cisagov/kev-data/main/known_exploited_vulnerabilities.json"
NVD_URL = "https://github.com/fkie-cad/nvd-json-data-feeds/releases/latest/download/CVE-{y}.json.xz"


def make_cv():
    """5 stratified folds, one group per publication week (CVEs of the same batch stay together)."""
    return StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)


# ---------------------------------------------------------------- data
def download():
    """Download the raw files once into data/raw/. Later runs reuse them (frozen snapshot)."""
    RAW.mkdir(parents=True, exist_ok=True)
    targets = [(KEV_URL, RAW / "kev.json")] + [(NVD_URL.format(y=y), RAW / f"CVE-{y}.json.xz") for y in YEARS]
    for url, path in targets:
        if not path.exists():
            print("downloading", path.name)
            urllib.request.urlretrieve(url, path)


def _cvss(metrics):
    v3 = metrics.get("cvssMetricV31") or metrics.get("cvssMetricV30") or []
    nvd = next((m for m in v3 if m.get("source") == "nvd@nist.gov"), None)
    best = nvd or (v3[0] if v3 else None)
    return (nvd["cvssData"]["baseScore"] if nvd else np.nan,
            best["source"] if best else None,
            best["cvssData"] if best else {})


def build_table():
    """One row per non-rejected CVE published since 2019, with the label. Same table as TD_4 Part II."""
    download()
    kev = json.load(open(RAW / "kev.json"))
    kev_date = {v["cveID"]: v["dateAdded"] for v in kev["vulnerabilities"]
                if pd.Timestamp(v["dateAdded"]) <= SNAPSHOT}
    rows = []
    for y in YEARS:
        for c in json.load(lzma.open(RAW / f"CVE-{y}.json.xz"))["cve_items"]:
            if c.get("vulnStatus") == "Rejected":
                continue
            nvd_score, source, d = _cvss(c.get("metrics", {}))
            cwes = [w["value"] for ws in c.get("weaknesses", []) for w in ws.get("description", [])]
            refs = c.get("references", [])
            rows.append({
                "cve": c["id"], "published": c["published"], "assigner": c.get("sourceIdentifier"),
                "status": c.get("vulnStatus"),
                "description": next((x["value"] for x in c.get("descriptions", []) if x["lang"] == "en"), ""),
                "cwe": next((w for w in cwes if w.startswith("CWE-")), None),
                "cvss_nvd": nvd_score, "cvss_source": source, "cvss_any": d.get("baseScore", np.nan),
                "AV": d.get("attackVector"), "AC": d.get("attackComplexity"), "PR": d.get("privilegesRequired"),
                "UI": d.get("userInteraction"), "S": d.get("scope"),
                "C": d.get("confidentialityImpact"), "I": d.get("integrityImpact"), "A": d.get("availabilityImpact"),
                "n_refs": len(refs),
                "has_exploit_ref": any("Exploit" in r.get("tags", []) for r in refs),
                "kev_date": kev_date.get(c["id"]),
            })
    df = pd.DataFrame(rows)
    df["published"] = pd.to_datetime(df["published"])
    df["kev_date"] = pd.to_datetime(df["kev_date"])
    df = df[df["published"] >= "2019-01-01"].reset_index(drop=True)
    df["year"] = df["published"].dt.year
    df["week"] = df["published"].dt.to_period("W").astype(str)
    df["desc_len"] = df["description"].str.split().str.len()
    df["lag_days"] = (df["kev_date"] - df["published"]).dt.days
    df["exploited"] = df["lag_days"] <= LABEL_WINDOW_DAYS
    return df


def _period(start, end):
    df = build_table()
    return df[(df["published"] >= start) & (df["published"] < end)].reset_index(drop=True)


def load_train():
    """Training period 2022-2023. Use it for EVERYTHING: exploration, CV, tuning, feature selection."""
    return _period(TRAIN_START, TRAIN_END)


def load_test():
    """Test period. Only for the single final evaluation in Week 4. Do not call it before."""
    return _period(TEST_START, TEST_END)


if __name__ == "__main__":
    tr = load_train()
    print(f"train {TRAIN_START} -> {TRAIN_END}: {len(tr)} CVEs, {tr['exploited'].sum()} exploited "
          f"({100 * tr['exploited'].mean():.2f}%), {tr['week'].nunique()} weeks")
    print(f"test  {TEST_START} -> {TEST_END}: kept aside")
