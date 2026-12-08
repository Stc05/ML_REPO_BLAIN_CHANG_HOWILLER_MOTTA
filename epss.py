"""Download EPSS scores from the FIRST API (module 4, owner: Maxime).
AI-assisted. Maxime chose the methods and what each part should do,
then read and checked the code and the results.

    from epss import download_epss
"""
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

BATCH_SIZE = 50        # CVEs per request
PAUSE = 1              # seconds between two requests (the API blocks us if we go too fast)


def ask_epss(cves, date):
    """Ask the FIRST API for the EPSS scores of a list of CVEs on a given date."""
    url = "https://api.first.org/data/v1/epss?cve=" + ",".join(cves) + "&date=" + date
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=30) as answer:
                rows = json.load(answer)["data"]
            return {row["cve"]: float(row["epss"]) for row in rows}

        except urllib.error.HTTPError as error:
            if error.code == 422:
                return {}                         # EPSS has no data for this date (a few days are missing)
            wait = 60 * (attempt + 1)             # 429 = too many requests: wait 1 min, then 2, 3...
            print("  HTTP", error.code, "for", date, "- waiting", wait, "s")
            time.sleep(wait)

        except Exception as error:                # network problem: wait and retry
            print("  retry", attempt + 1, "for", date, "-", error)
            time.sleep(5)

    print("  gave up on", date)
    return {}


def download_epss(cves, published, file, max_delay=7, fill_gaps=False):
    """EPSS score of each CVE on the day after its publication.

    If there is no score that day, we take the first one available up to `max_delay` days after.
    The result is saved in `file`. If the file already exists, we just load it
    (unless fill_gaps=True, which asks the API again for the CVEs still without a score).
    """
    file = Path(file)
    cves = list(cves)
    publication_day = pd.Series(pd.to_datetime(pd.Series(published)).dt.normalize().values, index=cves)

    if file.exists():
        epss = pd.read_csv(file)
        epss.loc[epss["epss"].isna(), "epss_date"] = None
        if not fill_gaps:
            print("Loaded saved EPSS scores:", len(epss))
            return epss
    else:
        file.parent.mkdir(parents=True, exist_ok=True)
        epss = pd.DataFrame({"cve": cves, "epss": np.nan, "epss_date": None})

    for delay in range(1, max_delay + 1):
        missing_cves = epss.loc[epss["epss"].isna(), "cve"]
        if len(missing_cves) == 0:
            break

        # date to ask for each missing CVE: publication day + delay
        ask_date = (publication_day[missing_cves] + pd.Timedelta(days=delay)).dt.strftime("%Y-%m-%d")
        cves_by_date = ask_date.groupby(ask_date).apply(lambda s: list(s.index))
        print(f"Day +{delay}: {len(missing_cves)} CVEs without a score, asking {len(cves_by_date)} dates")

        for n, (date, day_cves) in enumerate(cves_by_date.items(), start=1):
            scores = {}
            for start in range(0, len(day_cves), BATCH_SIZE):
                scores.update(ask_epss(day_cves[start:start + BATCH_SIZE], date))
                time.sleep(PAUSE)

            found = epss["cve"].isin(scores.keys()) & epss["epss"].isna()
            epss.loc[found, "epss"] = epss.loc[found, "cve"].map(scores)
            epss.loc[found, "epss_date"] = date

            if n % 50 == 0:
                print("  ", n, "/", len(cves_by_date), "dates done")
                epss.to_csv(file, index=False)   # save often, so nothing is lost if it stops

        epss.to_csv(file, index=False)

    print("CVEs still without an EPSS score:", epss["epss"].isna().sum(), "/", len(epss))
    return epss
