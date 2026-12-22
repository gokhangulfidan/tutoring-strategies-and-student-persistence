from collections import Counter, defaultdict
import numpy as np
import hashlib
import json
import re
from core import (
    check_run,
    config,
    immutable_json,
    load_split,
    normalized,
    paths,
    process_lock,
    read_json,
    require,
    role,
    sha,
    source_hashes,
    vector,
)

from settings import SOURCE_ORDER_SALT


def source_order(row):
    return hashlib.sha256(SOURCE_ORDER_SALT + row["parent_id"].encode("ascii")).hexdigest()


def eligible(rows):
    c = config()["source_selection"]
    vectors = defaultdict(set)
    for r in rows:
        vectors[(role(r["role"]), normalized(r["response"]))].add(tuple(vector(r)))
    result = []
    seen = set()
    students = Counter()
    for r in sorted(rows, key=source_order):
        key = (role(r["role"]), normalized(r["response"]))
        if not c["minimum_words"] <= len(r["response"].split()) <= c["maximum_words"]:
            continue
        if len(vectors[key]) != 1 or key in seen:
            continue
        if students[r["student_id"]] >= c["max_source_rows_per_student"]:
            continue
        if len(re.findall(r"[A-Za-z]{2,}", r["response"])) < 2:
            continue
        seen.add(key)
        students[r["student_id"]] += 1
        result.append(
            {
                k: r[k]
                for k in [
                    "parent_id",
                    "annotated_row_index",
                    "student_id",
                    "thread_id",
                    "role",
                    "response",
                ]
            }
            | {"labels": vector(r), "normalized_role": role(r["role"])}
        )
    return result


def make_plan(rows):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD
    from sklearn.preprocessing import normalize

    sources = eligible(rows)
    require(len(sources) >= 100, "Insufficient eligible original sources")
    cfg = config()["source_selection"]
    rng = np.random.default_rng(config()["seed"])
    tf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True)
    x = tf.fit_transform([r["response"] for r in sources])
    dimensions = min(cfg["svd_dimensions"], x.shape[1] - 1, len(sources) - 1)
    svd = TruncatedSVD(n_components=dimensions, random_state=42)
    emb = normalize(svd.fit_transform(x)).astype(np.float32)
    groups = defaultdict(list)
    for i, r in enumerate(sources):
        groups[(r["normalized_role"], tuple(r["labels"]))].append(i)
    keys = sorted(k for k, v in groups.items() if len({sources[i]["student_id"] for i in v}) >= 2)
    require(keys, "No cross-student same-label parents")
    weights = np.asarray([len(groups[k]) ** cfg["quota_power"] for k in keys])
    weights /= weights.sum()
    raw = weights * cfg["pair_budget"]
    quotas = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - quotas), kind="stable")[: cfg["pair_budget"] - int(quotas.sum())]:
        quotas[i] += 1
    plans = []
    summary = []
    for key, quota in zip(keys, quotas):
        ids = np.asarray(groups[key])
        used = set()
        uses = Counter()
        made = []

        max_trials = max(100, int(quota) * 20)
        for _ in range(max_trials):
            if len(made) >= int(quota):
                break
            least = min(uses[int(i)] for i in ids)
            pool = [int(i) for i in ids if uses[int(i)] == least]
            a = int(rng.choice(pool))
            partners = [
                int(i)
                for i in ids
                if i != a
                and sources[int(i)]["student_id"] != sources[a]["student_id"]
                and (min(a, int(i)), max(a, int(i))) not in used
            ]
            if not partners:
                uses[a] += 1
                continue
            if len(partners) > cfg["candidate_partners"]:
                partners = rng.choice(partners, cfg["candidate_partners"], replace=False).tolist()

            b = min(
                partners,
                key=lambda i: (float(emb[a] @ emb[i]) + 0.025 * uses[i], sources[i]["parent_id"]),
            )
            used.add((min(a, b), max(a, b)))
            uses[a] += 1
            uses[b] += 1
            made.append(
                {
                    "a": sources[a]["parent_id"],
                    "b": sources[b]["parent_id"],
                    "labels": list(key[1]),
                    "role": key[0],
                    "cosine_lsa": float(emb[a] @ emb[b]),
                    "stratum": key[0] + "|" + "".join(map(str, key[1])),
                }
            )
        summary.append(
            {
                "stratum": key[0] + "|" + "".join(map(str, key[1])),
                "eligible_sources": len(ids),
                "requested_pairs": int(quota),
                "planned_pairs": len(made),
            }
        )
        plans.extend(made)

    rng.shuffle(plans)
    for i, p in enumerate(plans):
        p.update(index=i, id=f"pair_{i:05d}")
    return (
        sources,
        plans,
        {
            "strata": summary,
            "eligible_sources": len(sources),
            "pairs": len(plans),
            "attempts": len(plans) * config()["generation"]["per_pair"],
            "svd_dimensions": dimensions,
            "svd_explained_variance": float(svd.explained_variance_ratio_.sum()),
        },
    )


def check_plan(out):
    check_run(out)
    lock = read_json(out / "PLAN_LOCK.json")
    require(all(sha(out / n) == v for n, v in lock.items()), "Source plan changed")
    return read_json(out / "sources.json"), read_json(out / "pairs.json")


def main():
    project, out = paths()
    rows = load_split(project, "train")
    out.mkdir(parents=True, exist_ok=True)
    with process_lock(out / "prepare.lock"):
        immutable_json(
            out / "RUN_LOCK.json",
            {"code": source_hashes(), "train_sha256": config()["split_sha256"]["train"]},
        )
        if (out / "PLAN_LOCK.json").exists():
            check_plan(out)
        else:
            sources, plan, summary = make_plan(rows)
            require(len(plan) >= 4096, "Too few distinct parent pairs; inspect source counts")
            immutable_json(out / "sources.json", sources)
            immutable_json(out / "pairs.json", plan)
            immutable_json(out / "source_summary.json", summary)
            immutable_json(
                out / "PLAN_LOCK.json",
                {n: sha(out / n) for n in ["sources.json", "pairs.json", "source_summary.json"]},
            )
        print(json.dumps(read_json(out / "source_summary.json"), indent=2))


if __name__ == "__main__":
    main()
