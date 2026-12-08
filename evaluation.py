"""Evaluation functions shared by the whole team (module 4, owner: Maxime).
AI-assisted. Maxime chose the methods and what each part should do,
then read and checked the code and the results.

    from evaluation import bootstrap_ci, catch_rate, compare_models, results_table
    from evaluation import save_predictions, load_predictions
    from evaluation import save_model, load_models          (final test, week 4)

"""
import os
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score


def catch_rate(y_true, scores, effort=0.05, seed=0):
    """If we patch the top `effort` share of CVEs (for example 0.05 = top 5%),
    what share of the exploited CVEs do we catch, and how precise is that list?

    Ties (many CVEs with the same score, like CVSS 9.8) are broken at random,
    with a fixed seed so the result is reproducible.
    """
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)

    rng = np.random.RandomState(seed)
    tie_breaker = rng.rand(len(scores))
    order = np.lexsort((tie_breaker, -scores))   # highest score first, random order among ties

    n_patched = int(np.ceil(effort * len(scores)))
    patched = order[:n_patched]
    caught = y_true[patched].sum()

    return {
        "effort": float(effort),
        "patched": n_patched,
        "caught": int(caught),
        "coverage": float(caught / y_true.sum()),       # share of exploited CVEs we caught
        "efficiency": float(caught / n_patched),        # share of patched CVEs that were really exploited
    }


def _week_resamples(weeks, n_boot, seed):
    """Draw the bootstrap resamples: each one is a list of week numbers, picked with replacement.

    Only the week numbers are kept (not the rows), so the resamples stay small in memory.
    """
    weeks = np.asarray(weeks)
    rows_of_week = {}
    for i, w in enumerate(weeks):
        rows_of_week.setdefault(w, []).append(i)
    week_rows = [np.array(rows) for rows in rows_of_week.values()]

    rng = np.random.RandomState(seed)
    picks = [rng.choice(len(week_rows), size=len(week_rows), replace=True) for _ in range(n_boot)]
    return week_rows, picks


def _score_resamples(metric, y_true, score_arrays, week_rows, picks):
    """Any metric: rebuild each resample and score it (run in a separate process)."""
    values = []
    for picked_weeks in picks:
        rows = np.concatenate([week_rows[k] for k in picked_weeks])
        if y_true[rows].sum() == 0:      # no positive in this resample: metric undefined, skip it
            continue
        values.append([metric(y_true[rows], s[rows]) for s in score_arrays])
    return values


def _fast_average_precision(y_true, score_arrays, week_rows, picks):
    """Average precision on every resample, without sorting again each time.

    A resample is the same CVEs, each one counted 0, 1, 2... times. So we sort the
    CVEs once by score, and for each resample we only count the exploited CVEs
    and all the CVEs above each score. Same result as average_precision_score
    on the rebuilt resample, but much faster.
    """
    week_of_row = np.empty(len(y_true), dtype=int)
    for k, rows in enumerate(week_rows):
        week_of_row[rows] = k

    rankings = []
    for scores in score_arrays:
        order = np.argsort(-scores, kind="mergesort")
        sorted_scores = scores[order]
        # last position of each group of equal scores (ties are one threshold, as in sklearn)
        ends = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(scores) - 1]
        rankings.append((order, y_true[order], ends))

    values = []
    for picked_weeks in picks:
        times = np.bincount(picked_weeks, minlength=len(week_rows))[week_of_row]   # how many times each CVE is drawn
        if (times * y_true).sum() == 0:
            continue
        row = []
        for order, sorted_y, ends in rankings:
            w = times[order]
            caught = np.cumsum(w * sorted_y)[ends]
            flagged = np.cumsum(w)[ends]
            precision = np.divide(caught, flagged, out=np.zeros(len(ends)), where=flagged > 0)
            row.append(np.sum(np.diff(caught, prepend=0) * precision) / caught[-1])
        values.append(row)
    return values


def _bootstrap(metric, y_true, score_arrays, weeks, n_boot, seed, n_jobs):
    """Metric of each score array on each resample, as an array (resamples x score arrays).

    The resamples are drawn first, in one go, so the result does not depend on n_jobs.
    Average precision uses the fast version above. Other metrics are spread over processes.
    """
    week_rows, picks = _week_resamples(weeks, n_boot, seed)
    if metric is average_precision_score:
        return np.array(_fast_average_precision(y_true, score_arrays, week_rows, picks))

    from joblib import Parallel, delayed

    n_batches = max(1, min(n_boot, 4 * (os.cpu_count() or 1)))
    batches = np.array_split(np.arange(n_boot), n_batches)
    results = Parallel(n_jobs=n_jobs)(
        delayed(_score_resamples)(metric, y_true, score_arrays, week_rows, [picks[i] for i in batch])
        for batch in batches
    )
    return np.array([v for batch_values in results for v in batch_values])


def bootstrap_ci(y_true, scores, weeks, metric=average_precision_score, n_boot=1000, seed=0, n_jobs=-1):
    """Metric + 95% confidence interval.

    We resample whole publication weeks, not single CVEs: CVEs of the same week
    are similar (same vendor batches), so resampling them one by one would
    give intervals that are too narrow.
    n_jobs: number of processes for metrics other than average precision (-1 = all the processors).
    """
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)

    values = _bootstrap(metric, y_true, [scores], weeks, n_boot, seed, n_jobs)[:, 0]
    low, high = np.percentile(values, [2.5, 97.5])
    return {"value": float(metric(y_true, scores)), "low": float(low), "high": float(high)}


def compare_models(y_true, scores_a, scores_b, weeks, metric=average_precision_score, n_boot=1000, seed=0, n_jobs=-1):
    """Is model A really better than model B? Paired bootstrap on the same CVEs.

    Returns the difference A - B with its 95% interval.
    If the interval contains 0, we can't say that one is better than the other.
    """
    y_true = np.asarray(y_true)
    scores_a = np.asarray(scores_a, dtype=float)
    scores_b = np.asarray(scores_b, dtype=float)

    # same resampling as bootstrap_ci, but both models are scored on the same resampled CVEs
    values = _bootstrap(metric, y_true, [scores_a, scores_b], weeks, n_boot, seed, n_jobs)
    low, high = np.percentile(values[:, 0] - values[:, 1], [2.5, 97.5])
    difference = metric(y_true, scores_a) - metric(y_true, scores_b)
    return {"difference": float(difference), "low": float(low), "high": float(high)}


def results_table(y_true, scores_by_model, weeks, n_boot=1000):
    """One line per model, always the same columns, so all our results can be compared.

    scores_by_model: a dict like {"CVSS": cvss_scores, "EPSS": epss_scores, "Baseline": baseline_scores}
    """
    import pandas as pd

    y_true = np.asarray(y_true)
    lines = []
    for name, scores in scores_by_model.items():
        ap = bootstrap_ci(y_true, scores, weeks, n_boot=n_boot)
        top1 = catch_rate(y_true, scores, 0.01)
        top5 = catch_rate(y_true, scores, 0.05)
        lines.append({
            "model": name,
            "avg precision": round(ap["value"], 4),
            "95% CI": f"[{ap['low']:.4f}, {ap['high']:.4f}]",
            "caught top 1%": top1["caught"],
            "caught top 5%": top5["caught"],
            "coverage top 5%": round(top5["coverage"], 3),
        })

    print(len(y_true), "CVEs,", y_true.sum(), "exploited, random level =", round(y_true.mean(), 4))
    return pd.DataFrame(lines).set_index("model")


# ---------------------------------------------------------------- sharing predictions between modules
PREDICTIONS_DIR = Path(__file__).resolve().parent / "data" / "predictions"


def save_predictions(name, cves, scores):
    """Save the out-of-fold scores of a model, so that module 4 can evaluate it.

    name:   short model name, for example "baseline_logistic"
    cves:   the CVE ids, in the same order as the scores
    scores: out-of-fold scores on the training period (cross_val_predict), never fitted on the same CVEs
    """
    import pandas as pd

    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame({"cve": list(cves), "score": np.asarray(scores, dtype=float)})
    table.to_csv(PREDICTIONS_DIR / f"{name}.csv", index=False)
    print("Saved", len(table), "predictions to", PREDICTIONS_DIR / f"{name}.csv")


def load_predictions():
    """All the saved predictions, as a dict {model name: table with columns cve, score}."""
    import pandas as pd

    return {f.stem: pd.read_csv(f) for f in sorted(PREDICTIONS_DIR.glob("*.csv"))}


# ---------------------------------------------------------------- sharing final models for the test (week 4)
MODELS_DIR = Path(__file__).resolve().parent / "data" / "models"


def save_model(name, model):
    """Save the final configuration of a model, for the single test of week 4 (notebook 05).

    model: a scikit-learn pipeline with the chosen hyperparameters, fitted or not.
    Notebook 05 refits a copy on the training period, so every model is trained on the same CVEs.
    It must work on the table of load_train_pubday() without "exploited" and LEAKY_COLUMNS.
    """
    import pickle

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(MODELS_DIR / f"{name}.pkl", "wb") as file:
        pickle.dump(model, file)
    print("Saved", name, "to", MODELS_DIR / f"{name}.pkl")


def load_models():
    """All the saved final models, as a dict {model name: model}."""
    import pickle

    models = {}
    for path in sorted(MODELS_DIR.glob("*.pkl")):
        with open(path, "rb") as file:
            models[path.stem] = pickle.load(file)
    return models
