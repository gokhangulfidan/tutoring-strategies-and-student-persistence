import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats, sparse
from statsmodels.stats.sandwich_covariance import cov_cluster_2groups
from statsmodels.stats.multitest import multipletests
from risk_weeks import LABELS
from hazards import matrix, grouped_fit, working


def prepare(z, links):
    n = len(z)
    a = pd.DataFrame(
        dict(
            i=links["expert_week"],
            tutor=links["expert_id"],
            scored=links["expert_scored"],
        )
    )
    memberships = (
        a[["i", "tutor"]]
        .drop_duplicates()
        .sort_values(["i", "tutor"])
        .groupby("i")
        .tutor.agg(tuple)
        .reindex(z.index)
    )
    members = [x if type(x) == tuple else () for x in memberships]
    u = np.array([len(x) for x in members])
    np.testing.assert_array_equal(u > 0, z.t0_expert > 0)
    expert = links["expert"]
    weeks = links["j"][expert]
    d = z.copy()
    d["t0_contacts"] = z.t0_expert
    d["t0_blank"] = np.bincount(a.i.values[~a.scored], minlength=n)
    d["t0_words"] = np.bincount(weeks, weights=links["words"][expert], minlength=n)
    np.testing.assert_array_equal(
        d.t0_contacts - d.t0_blank, np.bincount(weeks, minlength=n)
    )
    for k, l in enumerate(LABELS):
        d["t0_pred_" + l] = np.bincount(
            weeks, weights=links["decisions"][expert, k], minlength=n
        )
    strict = (z.t0_expert > 0) & z.t0_contacts.eq(z.t0_expert)
    return (
        d,
        members,
        {
            "one_expert_no_peers": strict & (u == 1),
            "experts_no_peers": strict,
            "expert_exposures_full_panel": np.ones(n, bool),
            "all_tutors": np.ones(n, bool),
        },
    )


def union_cov(infl, students, member):
    uniq, ix = np.unique(students, return_inverse=True)
    v = np.zeros((len(uniq), infl.shape[1]))
    np.add.at(v, ix, infl)
    vs = v.T @ v

    def indicator(ss):
        who = pd.factorize(np.asarray([i for s in ss for i in s], dtype="int64"))[0]
        col = np.repeat(np.arange(len(ss)), [len(s) for s in ss])
        return sparse.csr_matrix(
            (np.ones(len(who), dtype=bool), (col, who)),
            shape=(len(ss), int(max(who)) + 1),
        )

    ordered = list(dict.fromkeys(member))
    code = {s: i for i, s in enumerate(ordered)}
    block = np.zeros((len(ordered), infl.shape[1]))
    np.add.at(block, [code[s] for s in member], infl)
    M = indicator(ordered)
    vv = np.zeros_like(vs)
    for start in range(0, len(ordered), 256):
        p = slice(start, start + 256)
        vv += block[p].T @ ((M[p] @ M.T) @ block)

    has = np.array([bool(v) for v in member])
    both = infl[has].T @ infl[has]
    idx = np.flatnonzero(has)
    order = idx[np.argsort(students[idx], kind="stable")]
    left = []
    right = []
    for jj in np.split(order, np.flatnonzero(np.diff(students[order])) + 1):
        if len(jj) > 1:
            sets = [set(member[i]) for i in jj]
            for k in range(len(jj)):
                for h in range(k):
                    if not sets[k].isdisjoint(sets[h]):
                        left.append(jj[k])
                        right.append(jj[h])
    if left:
        cross = infl[left].T @ infl[right]
        both += cross + cross.T
    cov = vs + vv - both
    if len(member) < 15000:
        Z = indicator(member)
        G = sparse.csr_matrix((np.ones(len(ix), bool), (np.arange(len(ix)), ix)))
        chk = np.zeros_like(vs)
        for q in range(0, len(ix), 256):
            sl = slice(q, q + 256)
            adj = (Z[sl] @ Z.T).maximum(G[sl] @ G.T)
            chk += infl[sl].T @ (adj @ infl)
        np.testing.assert_allclose(cov, chk, rtol=1e-8, atol=1e-12)
    return (cov + cov.T) / 2


def effect(b, se, df):
    dist = stats.t(df) if df else stats.norm
    crit = dist.ppf(0.975)
    return dict(
        beta=b,
        se=se,
        HR=np.exp(b),
        lower95=np.exp(b - crit * se),
        upper95=np.exp(b + crit * se),
        p=2 * dist.sf(abs(b / se)),
    )


def results(name, d, members):
    x = matrix(d)
    if name != "all_tutors" and "expert_share" in x:
        np.testing.assert_array_equal(x.expert_share, x.any_reply)
        x = x.drop(columns=["expert_share"])
    student = d.account.to_numpy()
    y = d.event.to_numpy(bool)
    b, V, eta, _ = grouped_fit(x, y, student)
    X = x.to_numpy(float)
    ix = [list(x).index(l) for l in LABELS]
    score, w = working(eta, y)
    H = X.T @ (w[:, None] * X)
    inv = np.linalg.inv(H)
    psi = X * score[:, None]
    infl = (psi @ inv)[:, ix]
    experts = len({t for group in members for t in group})
    if name == "one_expert_no_peers":
        tutors = np.array([group[0] for group in members])
        two, student_only, _ = cov_cluster_2groups(
            (psi, inv), student, tutors, use_correction=True
        )
        np.testing.assert_allclose(student_only, V, rtol=1e-7, atol=1e-10)
        meth = {
            "student": (V[np.ix_(ix, ix)], None),
            "student_and_tutor": (
                two[np.ix_(ix, ix)],
                min(experts, len(set(student))) - 1,
            ),
        }
    else:
        meth = {
            "shared_student_or_any_expert": (union_cov(infl, student, members), None)
        }
    for method, (cov, df) in meth.items():
        if np.linalg.eigvalsh(cov).min() <= 0:
            raise ValueError("Nonpositive covariance matrix")
        rows = [
            dict(
                model=name,
                cluster=method,
                term=l,
                weeks=len(d),
                students=d.account.nunique(),
                experts=experts,
                **effect(b[ix[j]], np.sqrt(cov[j, j]), df)
            )
            for j, l in enumerate(LABELS)
        ]
        for row, p in zip(
            rows, multipletests([r["p"] for r in rows], method="holm")[1]
        ):
            yield dict(**row, p_holm=p)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("risk_directory", type=Path)
    parser.add_argument("output_csv", type=Path)
    args = parser.parse_args()
    z = pd.read_parquet(args.risk_directory / "risk_weeks.parquet")
    with np.load(args.risk_directory / "scored_reply_links.npz") as f:
        d, members, masks = prepare(z, dict(f))
    all_rows = []
    for name, mask in masks.items():
        ix = np.flatnonzero(mask)
        frame = (z if name == "all_tutors" else d).iloc[ix]
        all_rows.extend(results(name, frame, [members[i] for i in ix]))
    pd.DataFrame(all_rows).to_csv(args.output_csv, mode="x", index=False)


if __name__ == "__main__":
    main()