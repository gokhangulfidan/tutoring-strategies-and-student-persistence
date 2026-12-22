import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from risk_weeks import LABELS, EPOCH
from hazards import matrix, grouped_fit, weibull, export_effect, likelihood


def descriptive_statistics(d, links):
    outcomes = [
        "avg_post_per_week",
        "s7_posts",
        "s7_starters",
        "s7_replies",
        "s7_mean_words",
        "s7_mean_unique",
    ] + ["t0_pred_" + LABELS[i] for i in (0, 1, 3, 2, 4)]
    summary = (
        d[outcomes]
        .agg(["mean", "median", "std", "min", "max"])
        .T.rename_axis("term")
        .reset_index()
    )
    contact = []
    for i in (0, 1, 3, 2, 4):
        label = LABELS[i]
        keep = links["decisions"][:, i]
        counts = np.bincount(links["j"][keep], minlength=len(d))
        np.testing.assert_array_equal(counts, d["t0_pred_" + label])
        exposed = counts > 0
        total = d.t0_contacts.to_numpy()[exposed]
        words = links["words"][keep]
        row = dict(
            strategy=label,
            replies=keep.sum(),
            weeks=exposed.sum(),
            students=d.account[exposed].nunique(),
            per_exposed_week=counts[exposed].mean(),
            words_sd=words.std(ddof=1),
        )
        for key, a in [("words", words), ("all_contacts", total)]:
            row[key + "_mean"] = a.mean()
            row[key + "_q25"], row[key + "_median"], row[key + "_q75"] = np.quantile(
                a, [0.25, 0.5, 0.75]
            )
        contact.append(row)
    return summary, pd.DataFrame(contact)


def designs(panel):
    for stage in (1, 2, 3):
        name = f"M{stage}"
        x = matrix(panel, stage)
        yield name, panel, x
        yield "total_only_" + name, panel, matrix(panel, stage, total_only=True)
        weekly = panel.avg_post_per_week
        rate = x.drop(columns=["starters", "replies"])
        rate["has_elapsed_day"] = weekly.notna().astype(float)
        rate["avg_post_per_week"] = (weekly - weekly.mean()).fillna(0)
        yield "rate_" + name, panel, rate
    yield "probability_sums", panel, matrix(panel, prob=True)
    yield "time_interaction", panel, matrix(panel, interact=True)
    eligible = panel.loc[panel.week >= 3]
    yield "lag_recent_matched", eligible, matrix(eligible, hist=14)
    yield "lag_distal_matched", eligible, matrix(eligible, hist=14, lag=7)
    yield "entry_month_M3", panel, matrix(panel)
    yield "weibull_M3", panel, matrix(panel)


def model_results(panel):
    estimates, tests, diagnostics, contact, fit = [], [], [], [], []
    for name, data, x in designs(panel):
        y = data.event.to_numpy()
        student = data.account.to_numpy()
        clusters = student
        if name == "entry_month_M3":
            clusters = (
                pd.DatetimeIndex(EPOCH + data.entry.to_numpy().astype("timedelta64[D]"))
                .to_period("M")
                .astype(str)
            )
        if name == "weibull_M3":
            terms, b, V, eta = weibull(x, data)
        else:
            terms = list(x)
            b, V, eta, _ = grouped_fit(x, y, clusters)
        se = np.sqrt(V.diagonal())
        if not (np.isfinite(b).all() and np.isfinite(se).all() and (se > 0).all()):
            raise ValueError(f"Invalid fit for {name}")
        for i, k in enumerate(terms):
            estimates.append(dict(model=name, term=k, **export_effect(b[i], se[i])))
        for group, cols in [
            ("strategies", LABELS),
            ("strategy_by_time", ["later_" + k for k in LABELS]),
        ]:
            if set(cols) <= set(terms):
                ix = [terms.index(k) for k in cols]
                w = b[ix] @ np.linalg.solve(V[np.ix_(ix, ix)], b[ix])
                tests.append(
                    dict(
                        model=name,
                        block=group,
                        df=len(ix),
                        wald=w,
                        p=stats.chi2.sf(w, len(ix)),
                    )
                )
        if name == "M3":
            for k, start, end in [
                ("reply_count_log1p", 6, 12),
                ("reply_mean_words_log1p", 10, 20),
            ]:
                change = np.log1p(end) - np.log1p(start)
                i = terms.index(k)
                contact.append(
                    {
                        "variable": k,
                        "from": start,
                        "to": end,
                        **export_effect(change * b[i], change * se[i]),
                    }
                )
            risk = -np.expm1(-np.exp(eta))
            weeks = pd.DataFrame(
                {"week": data.week.to_numpy().clip(max=27), "pred": risk, "observed": y}
            )
            for week, group in weeks.groupby("week"):
                diagnostics.append(
                    dict(
                        week=week,
                        n=len(group),
                        observed=group.observed.mean(),
                        fitted=group.pred.mean(),
                    )
                )
        fit.append(
            dict(
                model=name,
                students=data.account.nunique(),
                weeks=len(data),
                events=int(y.sum()),
                clusters=len(np.unique(clusters)),
                AIC=2 * (len(b) - likelihood(eta, y)),
            )
        )
    return dict(
        coefficients=estimates,
        joint_tests=tests,
        weekly_fit=diagnostics,
        contact_contrasts=contact,
        model_fit=fit,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("risk_directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = pd.read_parquet(args.risk_directory / "risk_weeks.parquet")
    with np.load(args.risk_directory / "scored_reply_links.npz") as f:
        summaries, contact = descriptive_statistics(
            data, {k: f[k] for k in ("words", "decisions", "j")}
        )
    args.output.mkdir(exist_ok=True, parents=True)
    summaries.to_csv(args.output / "descriptive_statistics.csv", index=False, mode="x")
    contact.to_csv(args.output / "tutor_contacts.csv", index=False, mode="x")
    for name, records in model_results(data).items():
        pd.DataFrame(records).to_csv(
            args.output / (name + ".csv"), index=False, mode="x"
        )


if __name__ == "__main__":
    main()