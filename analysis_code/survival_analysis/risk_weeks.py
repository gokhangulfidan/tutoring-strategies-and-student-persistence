import argparse
from pathlib import Path
import numpy as np
import pandas as pd

LABELS = [
    "cognitive_scaffolding",
    "affective_support",
    "metacognitive_support",
    "direct_guidance",
    "regarding_tutoring",
]

EPOCH = np.datetime64("2010-01-01", "D")
STRIDE = 8192
START, END = [
    int((np.datetime64(day, "D") - EPOCH).astype(int))
    for day in ("2014-01-01", "2020-12-31")
]


def windows(daily, accounts, entry, start, lag):
    left = np.maximum(entry, start - lag - 7)
    right = np.maximum(entry, start - lag)
    keys = daily.index.to_numpy()
    ix = np.searchsorted(keys, accounts * STRIDE + left)
    jx = np.searchsorted(keys, accounts * STRIDE + right)
    result = {}
    for name in daily:
        sums = np.r_[0.0, np.cumsum(daily[name].to_numpy(), dtype=float)]
        result[name] = sums[jx] - sums[ix]
    return pd.DataFrame(result)


def first_gap(activity, gap):
    silence = activity.next_day.fillna(END + 1) - activity.day - 1
    return activity.loc[silence >= gap].drop_duplicates("account").set_index("account")


def load(forum, forecasts):
    fields = ["id", "id2", "ts_created", "useraccount_id", "name", "content"]
    scores = ["prob_" + l for l in LABELS]
    raw = pd.read_csv(
        forum,
        keep_default_na=False,
        encoding="utf-8-sig",
        usecols=fields,
        chunksize=60000,
    )
    pred = pd.read_csv(forecasts, float_precision="round_trip", chunksize=60000)
    pieces = []
    offset = 0
    for a, b in zip(raw, pred, strict=True):
        np.testing.assert_array_equal(b.source_row, np.arange(offset, offset + len(a)))
        for k, f in (
            ("id", "thread_id"),
            ("id2", "post_order"),
            ("ts_created", "ts_created"),
            ("useraccount_id", "author_account_id"),
        ):
            np.testing.assert_array_equal(a[k], b[f])
        roles = (
            a.name.str.extract(r"^(Student|[PE]T\s*<\s*\d+\s*>)$", expand=False)
            .str[:2]
            .map({"St": "Student", "PT": "Peer Tutor", "ET": "Expert Tutor"})
        )
        np.testing.assert_array_equal(roles, b.author_role)
        words = a.content.str.count(r"\S+").to_numpy("int32")
        valid = words > 0
        np.testing.assert_array_equal(valid, b.status == "scored")
        p = b[scores].to_numpy(float)
        if not (
            np.isnan(p[~valid]).all() and ((0 <= p[valid]) & (p[valid] <= 1)).all()
        ):
            raise ValueError("Inconsistent scores or blank messages")
        t = b[["thread_id", "post_order", "author_account_id", *scores]].copy()
        t["time"] = pd.to_datetime(
            a.ts_created, format="%Y-%m-%d %H:%M:%S", errors="raise"
        )
        t["words"] = words
        t["student"] = roles == "Student"
        t["expert"] = roles == "Expert Tutor"
        pieces.append(t)
        offset += len(a)
    return pd.concat(pieces, ignore_index=True)


def weekly_activity(account, days, entry, cohort):
    active = cohort[account] & (days >= entry[account]) & (days <= END)
    keys = np.unique(account[active] * STRIDE + days[active])
    activity = pd.DataFrame(dict(account=keys // STRIDE, day=keys % STRIDE))
    activity["next_day"] = activity.groupby("account", sort=False).day.shift(-1)
    events = first_gap(activity, 28)
    allids = np.flatnonzero(cohort)
    entry0 = entry[allids]
    onset = events.day.reindex(allids).fillna(2 * STRIDE).to_numpy(dtype=int) + 1
    remaining = (END - 27 - entry0) // 7
    weeks = np.maximum(0, np.minimum(remaining, (onset - entry0 + 6) // 7))
    a = np.repeat(allids, weeks)
    n = np.arange(len(a)) - np.repeat(np.cumsum(weeks) - weeks, weeks)
    starts = entry[a] + 1 + 7 * n
    y = (starts <= np.repeat(onset, weeks)) & (np.repeat(onset, weeks) < starts + 7)
    frame = pd.DataFrame(
        {
            "account": a,
            "entry": entry[a],
            "start": starts,
            "week": n + 1,
            "event": y.astype(int),
        }
    )
    if (starts + 6 + 27 > END).any() or frame.loc[y, "account"].duplicated().any():
        raise ValueError("Invalid event or censoring time")
    dates = pd.DatetimeIndex(EPOCH + starts.astype("timedelta64[D]"))
    frame["year"], frame["month"] = dates.year, dates.month
    return frame


def student_history(d, posts, account, days, counts):
    student = posts.student.to_numpy()
    np.testing.assert_array_equal(np.flatnonzero(student), counts[:, 0])
    s = posts.loc[student]
    aid = account[student]
    daily = (
        pd.DataFrame(
            {
                "starters": (s.post_order == 0).to_numpy(int),
                "replies": (s.post_order > 0).to_numpy(int),
                "posts": 1,
                "words": counts[:, 1],
                "unique": counts[:, 2],
            }
        )
        .groupby(aid * STRIDE + days[student])
        .sum()
    )
    np.testing.assert_array_equal(daily.posts, daily.starters + daily.replies)
    for lag in (7, 14):
        z = windows(
            daily, d.account.to_numpy(), d.entry.to_numpy(), d.start.to_numpy(), lag
        )
        for k in ("posts", "starters", "replies"):
            d[f"s{lag}_{k}"] = z[k]
        for k in ("words", "unique"):
            d[f"s{lag}_mean_{k}"] = z[k] / z.posts.clip(lower=1)
    ts = s.time.to_numpy(dtype="datetime64[us]").astype(np.int64)
    order = np.lexsort((ts, aid))
    ts = ts[order]
    keys = (aid * STRIDE + days[student])[order]
    base = d.account.to_numpy() * STRIDE
    ix = np.searchsorted(keys, base)
    end = np.searchsorted(keys, base + d.start.to_numpy() - 7)
    total = end - ix
    np.testing.assert_array_equal(
        total, d.groupby("account", sort=False).s7_posts.cumsum()
    )
    span = np.zeros_like(total)
    ok = total > 0
    span[ok] = (ts[end[ok] - 1] - ts[ix[ok]]) // 86_400_000_000
    d["avg_post_per_week"] = np.divide(
        7.0 * total, span, out=np.full(len(d), np.nan), where=span > 0
    )


def contacts(d, posts, account, accounts, days, cutoffs):
    first = (
        posts.loc[posts.student]
        .groupby("thread_id")
        .agg(
            owner=("author_account_id", "min"),
            other=("author_account_id", "max"),
            time=("time", "min"),
        )
    )
    if not first.owner.eq(first.other).all():
        raise ValueError("Multiple focal students")
    lookup = first.reindex(posts.thread_id)
    recipient = pd.Index(accounts).get_indexer(lookup.owner)
    link = (
        (~posts.student.to_numpy())
        & (recipient >= 0)
        & (recipient != account)
        & (lookup.time.to_numpy() < posts.time.to_numpy())
    )
    del first, lookup
    key = d.account.to_numpy() * STRIDE + d.start.to_numpy()
    if not (np.diff(key) > 0).all():
        raise ValueError("Risk weeks out of order")
    ix = np.flatnonzero(link)
    words = posts.words.to_numpy()
    for lag in (0, 7):
        dest = np.searchsorted(
            key, recipient[ix] * STRIDE + days[ix] + lag, side="right"
        )
        i = dest.clip(max=len(d) - 1)
        off = d.start.to_numpy()[i] - days[ix]
        keep = (
            (dest < len(d))
            & (d.account.to_numpy()[i] == recipient[ix])
            & (days[ix] >= d.entry.to_numpy()[i])
            & (off > lag)
            & (off <= lag + 7)
        )
        r, j = ix[keep], i[keep]
        prefix = f"t{lag}_"

        def tally(x=None):
            return np.bincount(j, weights=x, minlength=len(d))

        expert = posts.expert.to_numpy()[r]
        d[prefix + "contacts"] = tally()
        d[prefix + "expert"] = tally(expert)
        d[prefix + "blank"] = tally(words[r] == 0)
        d[prefix + "words"] = tally(words[r])
        for k, l in enumerate(LABELS):
            values = posts["prob_" + l].to_numpy()[r]
            d[prefix + "pred_" + l] = tally(values >= cutoffs[k])
            d[prefix + "prob_" + l] = tally(np.nan_to_num(values))
        if lag == 0:
            scored = words[r] > 0
            linked = dict(
                r=r[scored],
                j=j[scored],
                expert=expert[scored],
                words=words[r[scored]],
                expert_week=j[expert],
                expert_id=account[r[expert]],
                expert_scored=scored[expert],
            )
    return linked


def select_thresholds(y_true, probabilities):
    from sklearn.metrics import precision_recall_curve

    thresholds = []
    for index, label in enumerate(LABELS):
        truth = y_true[:, index]
        if not (0 < truth.sum() < len(truth)):
            raise ValueError(f"Validation label {label} needs both classes")
        precision, recall, candidates = precision_recall_curve(
            truth, probabilities[:, index]
        )
        f1 = np.divide(
            2 * precision[:-1] * recall[:-1],
            precision[:-1] + recall[:-1],
            out=np.zeros(len(candidates)),
            where=(precision[:-1] + recall[:-1]) > 0,
        )
        thresholds.append(float(candidates[np.flatnonzero(f1 == f1.max())[-1]]))
    return np.asarray(thresholds, dtype=float)


def load_thresholds(args):
    if args.thresholds_csv is not None:
        if args.validation_csv is not None or args.validation_scores is not None:
            raise ValueError(
                "Specify either --thresholds-csv or --validation-csv/--validation-scores"
            )
        table = pd.read_csv(args.thresholds_csv)
        if "seed" in table.columns and table["seed"].nunique() != 1:
            raise ValueError("thresholds.csv must contain a single seed")
        values = (
            table.set_index("label", verify_integrity=True)
            .loc[LABELS, "threshold"]
            .to_numpy(float)
        )
        if not (np.isfinite(values).all() and ((values >= 0) & (values <= 1)).all()):
            raise ValueError("Invalid thresholds in thresholds.csv")
        return values
    if args.validation_csv is None or args.validation_scores is None:
        raise ValueError(
            "Provide either --thresholds-csv or both --validation-csv and --validation-scores"
        )
    valid = pd.read_csv(args.validation_csv, keep_default_na=False)
    scores = np.load(args.validation_scores)
    if scores.shape != (len(valid), len(LABELS)):
        raise ValueError("Validation scores shape does not match validation CSV")
    y_true = valid[LABELS].to_numpy(dtype=np.int8)
    return select_thresholds(y_true, scores)


def construct(posts, counts, cutoffs):
    account, accounts = pd.factorize(posts.author_account_id, sort=True)
    student = posts.student.to_numpy()
    days = (posts.time.to_numpy().astype("datetime64[D]") - EPOCH).astype(int)
    if (account < 0).any() or days.min() <= 0 or days.max() >= STRIDE - 500:
        raise ValueError("Invalid account or calendar day")
    entry = np.full(len(accounts), STRIDE, dtype=np.int64)
    np.minimum.at(entry, account[student], days[student])
    cohort = (entry >= START) & (entry <= END)
    d = weekly_activity(account, days, entry, cohort)
    student_history(d, posts, account, days, counts)
    links = contacts(d, posts, account, accounts, days, cutoffs)
    r = links["r"]
    links["decisions"] = np.column_stack(
        [posts["prob_" + l].to_numpy()[r] >= c for l, c in zip(LABELS, cutoffs)]
    )
    links["thresholds"] = cutoffs
    return d, links


def main():
    parser = argparse.ArgumentParser()
    for key in ("forum_csv", "forum_predictions", "word_counts_npz", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--thresholds-csv", type=Path)
    parser.add_argument("--validation-csv", type=Path)
    parser.add_argument("--validation-scores", type=Path)
    args = parser.parse_args()
    cutoffs = load_thresholds(args)
    args.output.mkdir(exist_ok=True, parents=True)
    posts = load(args.forum_csv, args.forum_predictions)
    panel, links = construct(
        posts, np.load(args.word_counts_npz)["counts"], cutoffs
    )
    with (args.output / "risk_weeks.parquet").open("xb") as f:
        panel.to_parquet(f, index=False)
    with (args.output / "scored_reply_links.npz").open("xb") as f:
        np.savez_compressed(f, **links)


if __name__ == "__main__":
    main()