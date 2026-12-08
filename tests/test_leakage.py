"""Leakage tests for module 1. Run from the repository root:  python tests/test_leakage.py
(also works with pytest if installed). The first three tests need no data."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

import publication_day as pubday
from common import LEAKY_COLUMNS, TEST_START, TRAIN_END, load_train, make_cv

T0 = pd.Timestamp("2023-01-01 10:00")
FULL = "NIST AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H"      # 9.8
LATER = "NIST AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:N/A:N"     # 7.5


def test_cvss_formula():
    """Our base score matches the official calculator on three known vectors."""
    assert pubday.cvss3_score(pubday._parse_vector(FULL)[1]) == 9.8
    assert pubday.cvss3_score(pubday._parse_vector(LATER)[1]) == 7.5
    assert pubday.cvss3_score(pubday._parse_vector("CVSS:3.1/AV:N/AC:L/PR:N/UI:R/S:C/C:L/I:L/A:N")[1]) == 6.1
    assert pubday._parse_vector("AV:N/AC:L/Au:N/C:P/I:P/A:P") is None      # CVSS v2 is ignored


def test_changes_after_cutoff_are_ignored():
    """A CVE scored 9.8 / CWE-79 at publication, re-scored 7.5 / CWE-787 a month later."""
    ev = pd.DataFrame([
        ["CVE-X", T0, "a", "New CVE Received", "CWE", "Added", None, "NIST CWE-79"],
        ["CVE-X", T0, "a", "New CVE Received", "CVSS V3.1", "Added", None, FULL],
        ["CVE-X", T0 + pd.Timedelta(days=30), "b", "Reanalysis", "CVSS V3.1", "Changed", FULL, LATER],
        ["CVE-X", T0 + pd.Timedelta(days=30), "b", "Reanalysis", "CWE", "Changed", "NIST CWE-79", "NIST CWE-787"],
    ], columns=pubday.COLS)
    cves = pd.DataFrame({"cve": ["CVE-X"], "published": [T0]})
    at_pub = pubday.reconstruct(cves, ev, cutoff_days=1).iloc[0]
    today = pubday.reconstruct(cves, ev, cutoff_days=None).iloc[0]
    assert (at_pub.cvss_nvd, at_pub.cwe, at_pub.C) == (9.8, "CWE-79", "HIGH")
    assert at_pub.last_change_used <= at_pub.cutoff
    assert (today.cvss_nvd, today.cwe, today.I) == (7.5, "CWE-787", "NONE")


def test_values_without_source_prefix():
    """Format used since 2025: no 'NIST' prefix, the event tells who wrote the value.
    The CNA scores 9.8 on publication, NVD analyses it (7.5) ten days later."""
    ev = pd.DataFrame([
        ["CVE-Y", T0, "a", "New CVE Received", "CVSS V3.1", "Added", None, FULL[5:]],
        ["CVE-Y", T0 + pd.Timedelta(days=10), "b", "Initial Analysis", "CVSS V3.1", "Added", None, LATER[5:]],
    ], columns=pubday.COLS)
    cves = pd.DataFrame({"cve": ["CVE-Y"], "published": [T0]})
    at_pub = pubday.reconstruct(cves, ev, cutoff_days=1).iloc[0]
    today = pubday.reconstruct(cves, ev, cutoff_days=None).iloc[0]
    assert pd.isna(at_pub.cvss_nvd) and at_pub.cvss_any == 9.8 and at_pub.cvss_source == "cna"
    assert today.cvss_nvd == 7.5 and today.cvss_cna == 9.8


def test_cna_values_from_today_when_history_has_no_initial_state():
    """2022-2023: the history only has NVD's analysis, the CNA's values come from today's record."""
    ev = pd.DataFrame([["CVE-Z", T0 + pd.Timedelta(days=5), "a", "Initial Analysis", "CVSS V3.1", "Added", None, FULL]],
                      columns=pubday.COLS)
    cves = pd.DataFrame({"cve": ["CVE-Z"], "published": [T0]})
    cna_today = pd.DataFrame({"cna_vec_today": [pubday._parse_vector(LATER)[1]], "cna_cwe_today": ["CWE-79"]},
                             index=pd.Index(["CVE-Z"], name="cve"))
    at_pub = pubday.reconstruct(cves, ev, cutoff_days=1, cna_today=cna_today).iloc[0]
    assert pd.isna(at_pub.cvss_nvd) and at_pub.cvss_any == 7.5 and at_pub.cwe == "CWE-79"
    assert at_pub.cna_values_from == "today's record"


def test_description_edited_after_cutoff():
    """2022-2023: no initial text in the history. The description is rewritten 40 days later
    (for example once the CVE is in KEV): we must keep the old text, not today's."""
    ev = pd.DataFrame([
        ["CVE-D", T0 + pd.Timedelta(days=5), "a", "Initial Analysis", "Evaluator Description", "Added", None, "NVD note"],
        ["CVE-D", T0 + pd.Timedelta(days=40), "b", "CVE Modified", "Description", "Changed",
         "Buffer overflow in X.", "Buffer overflow in X, exploited in the wild."],
    ], columns=pubday.COLS)
    cves = pd.DataFrame({"cve": ["CVE-D"], "published": [T0]})
    at_pub = pubday.reconstruct(cves, ev, cutoff_days=1).iloc[0]
    today = pubday.reconstruct(cves, ev, cutoff_days=None).iloc[0]
    assert at_pub.description == "Buffer overflow in X." and at_pub.description_from.startswith("old text")
    assert today.description == "Buffer overflow in X, exploited in the wild."


def test_features_are_not_leaky():
    forbidden = set(LEAKY_COLUMNS) | {"exploited", "cvss_nvd", "cvss_source", "cve", "week", "year",
                                      "cna_values_from", "description_from", "last_change_used", "cutoff"}
    assert not set(pubday.FEATURES) & forbidden


def test_train_and_test_periods_do_not_overlap():
    assert pd.Timestamp(TRAIN_END) <= pd.Timestamp(TEST_START)


def test_saved_values_come_from_before_the_cutoff():
    if not pubday.OUT.exists():
        print("  skipped: run notebooks/01_data.ipynb first")
        return
    rec = pubday.load_saved()
    assert (rec["last_change_used"].isna() | (rec["last_change_used"] <= rec["cutoff"])).all()


def test_cv_never_splits_a_week():
    train = load_train()
    for tr, va in make_cv().split(train, train["exploited"], groups=train["week"]):
        assert not set(train["week"].iloc[tr]) & set(train["week"].iloc[va])


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("OK", name)
