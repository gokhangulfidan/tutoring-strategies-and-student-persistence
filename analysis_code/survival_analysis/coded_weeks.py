import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from hazards import grouped_fit, working, export_effect
from risk_weeks import LABELS


def align(panel, links, manifest, mapping):
    m = mapping.set_index("annotated_row_index", verify_integrity=True).loc[
        manifest.annotated_row_index
    ]
    for k in ("thread_id", "order", "user_id"):
        np.testing.assert_array_equal(m[k], manifest[k])
    pos = pd.Index(links["r"]).get_indexer(m.matched_all_post_row_index)
    keep = (pos >= 0) & m.text_agreement.eq("agree").to_numpy()
    rows = links["j"][pos[keep]]
    human = manifest.loc[keep, LABELS].groupby(rows).sum()
    q = panel.loc[human.index]
    q = q.loc[q.t0_contacts == pd.Series(rows).value_counts().reindex(q.index)]
    return (
        q,
        human.loc[q.index],
        q[["t0_pred_" + l for l in LABELS]].set_axis(LABELS, axis=1),
    )


def design(z):
    X = pd.DataFrame({"intercept": np.ones(len(z))}, index=z.index)
    for h, v0 in [
        ("risk", np.searchsorted([1, 2, 4, 8], z.week)),
        ("year", z.year),
        ("quarter", (z.month - 1) // 3),
    ]:
        for val in sorted(set(v0))[1:]:
            X[h + str(val)] = (v0 == val).astype(float)
    n = z.t0_contacts
    X["volume"] = np.log1p(n)
    X["length"] = np.log1p(z.t0_words / (n - z.t0_blank))
    X["expert"] = z.t0_expert / n
    if (z.t0_blank / n).nunique() > 1:
        X["blank"] = z.t0_blank / n

    X["posted"] = (z.s7_posts > 0).astype(float)
    X["starts"] = np.log1p(z.s7_starters)
    X["replies"] = np.log1p(z.s7_replies)
    X["words"] = z.s7_mean_words / 5
    X["unique"] = z.s7_mean_unique / 5
    return X


def fit(q, counts):
    x = design(q).join(counts.astype(float))
    student = q.account.to_numpy()
    y = q.event.to_numpy(bool)
    b, V, eta, _ = grouped_fit(x, y, student)
    scores, w = working(eta, y)
    n, k = x.shape
    X = x.to_numpy(float)
    H = X.T @ (w[:, None] * X)
    S = pd.DataFrame(X * scores[:, None]).groupby(student, sort=True).sum().to_numpy()
    g = len(S)
    influence = np.linalg.solve(H, S.T).T * np.sqrt(g / (g - 1) * (n - 1) / (n - k))
    np.testing.assert_allclose(influence.T @ influence, V, atol=1e-9)
    return b[-5:], influence[:, -5:]


def main():
    parser = argparse.ArgumentParser()
    for arg in ("risk_directory", "split_manifest", "timestamp_mapping", "output_csv"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    panel = pd.read_parquet(args.risk_directory / "risk_weeks.parquet")
    with np.load(args.risk_directory / "scored_reply_links.npz") as links:
        q, human, predicted = align(
            panel,
            links,
            pd.read_csv(args.split_manifest),
            pd.read_csv(args.timestamp_mapping),
        )
    a, u = fit(q, human)
    b, v = fit(q, predicted)
    rows = []
    for kind, coef, inf in [
        ("human", a, u),
        ("predicted", b, v),
        ("predicted_over_human", b - a, v - u),
    ]:
        for i, k in enumerate(LABELS):
            rows.append(
                dict(
                    measure=kind,
                    strategy=k,
                    weeks=len(q),
                    **export_effect(coef[i], np.linalg.norm(inf[:, i]))
                )
            )
    pd.DataFrame(rows).to_csv(args.output_csv, index=False, mode="x")


if __name__ == "__main__":
    main()