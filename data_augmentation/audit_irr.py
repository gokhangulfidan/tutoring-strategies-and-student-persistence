import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
from core import LABELS, paths, read_csv, read_json, require, sha, write_csv, write_json

CHECKS = [
    "all_five_supported",
    "role_correct",
    "natural_message",
    "facts_math_valid",
    "new_situation",
]
DIRECT_CHECKS = [c for c in CHECKS if c != "all_five_supported"]
LABEL_FIELDS = ["reviewed_" + k for k in LABELS]
BLIND_BASE = ["candidate_id", "pair_sha256", "role", "source_a", "source_b", "candidate_response"]
CODING_FIELDS = (
    ["reviewer", "reason"]
    + DIRECT_CHECKS
    + LABEL_FIELDS
)


def stratum_key(row, mode):
    if mode == "role":
        return row["role"]
    if mode == "stratum":
        labels = "".join(str(v) for v in json.loads(row["target_labels"]))
        return f"{row['role']}|{labels}"
    return "all"


def allocate_quotas(counts, n):
    total = sum(counts.values())
    require(n <= total, f"Requested {n} samples but only {total} rows exist")
    keys = sorted(counts)
    if len(keys) == 1:
        return {keys[0]: n}
    raw = {k: counts[k] * n / total for k in keys}
    quotas = {k: min(counts[k], int(raw[k])) for k in keys}
    if n >= len(keys):
        for k in keys:
            if quotas[k] == 0 and counts[k] > 0:
                quotas[k] = 1
    while sum(quotas.values()) > n:
        eligible = [k for k in keys if quotas[k] > 1]
        if not eligible:
            eligible = [k for k in keys if quotas[k] > 0]
        pick = max(eligible, key=lambda k: (quotas[k] - raw[k], quotas[k], k))
        quotas[pick] -= 1
    remaining = n - sum(quotas.values())
    if remaining > 0:
        candidates = sorted(
            [k for k in keys if quotas[k] < counts[k]],
            key=lambda k: (-(raw[k] - quotas[k]), k),
        )
        idx = 0
        while remaining > 0:
            k = candidates[idx % len(candidates)]
            if quotas[k] < counts[k]:
                quotas[k] += 1
                remaining -= 1
            idx += 1
    return quotas


def create_sample(template_path, output_csv, manifest_path, n, seed, stratify, include_targets):
    rows = read_csv(template_path)
    require(rows, "Template CSV is empty")
    require(n >= 1, "Sample size must be positive")
    rng = random.Random(seed)
    groups = defaultdict(list)
    for r in rows:
        groups[stratum_key(r, stratify)].append(r)
    counts = {k: len(v) for k, v in groups.items()}
    quotas = allocate_quotas(counts, n)
    selected = []
    for k in sorted(groups):
        pool = sorted(groups[k], key=lambda r: r["candidate_id"])
        selected.extend(rng.sample(pool, quotas[k]))
    rng.shuffle(selected)
    base_fields = BLIND_BASE + (["target_labels"] if include_targets else [])
    extra_fields = (["all_five_supported", "decision"] if include_targets else []) + CODING_FIELDS
    blind_rows = []
    for r in selected:
        item = {k: r[k] for k in base_fields}
        for k in extra_fields:
            item[k] = ""
        blind_rows.append(item)
    write_csv(output_csv, blind_rows, fields=base_fields + extra_fields)
    manifest = {
        "template_csv": str(template_path),
        "template_sha256": sha(template_path),
        "sample_csv": str(output_csv),
        "sample_sha256": sha(output_csv),
        "seed": seed,
        "stratify": stratify,
        "include_targets": include_targets,
        "n": len(selected),
        "strata_counts": counts,
        "strata_quotas": quotas,
        "items": {
            r["candidate_id"]: {
                "pair_sha256": r["pair_sha256"],
                "target_labels": r["target_labels"],
                "stratum": stratum_key(r, stratify),
            }
            for r in selected
        },
    }
    write_json(manifest_path, manifest)
    print(json.dumps({"n": len(selected), "sample_csv": str(output_csv), "manifest": str(manifest_path)}, indent=2))


def derive_all_five(target_labels, row):
    expected = [str(v) for v in json.loads(target_labels)]
    observed = [row["reviewed_" + k] for k in LABELS]
    if observed == expected:
        return "yes"
    if any(o != "uncertain" and o != e for o, e in zip(observed, expected)):
        return "no"
    return "uncertain"


def derive_decision(row, all_five):
    all_checks = [row[c] for c in DIRECT_CHECKS] + [all_five]
    return "accept" if all(v == "yes" for v in all_checks) else "reject"


def safe_div(num, den):
    return None if den == 0 else num / den


def cohens_kappa(a, b):
    n = len(a)
    if n == 0:
        return None
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    ca = Counter(a)
    cb = Counter(b)
    cats = set(ca) | set(cb)
    pe = sum((ca[c] / n) * (cb[c] / n) for c in cats)
    if 1.0 - pe == 0.0:
        return None
    return (po - pe) / (1.0 - pe)


def gwets_ac1(a, b, categories):
    n = len(a)
    q = len(categories)
    if n == 0 or q <= 1:
        return None
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    ca = Counter(a)
    cb = Counter(b)
    pe = sum(((ca[c] + cb[c]) / (2.0 * n)) * (1.0 - (ca[c] + cb[c]) / (2.0 * n)) for c in categories) / (q - 1)
    if 1.0 - pe == 0.0:
        return None
    return (po - pe) / (1.0 - pe)


def binary_metrics(ref, pred, pos, neg):
    pairs = [(r, p) for r, p in zip(ref, pred) if r in (pos, neg) and p in (pos, neg)]
    tp = sum(1 for r, p in pairs if r == pos and p == pos)
    fp = sum(1 for r, p in pairs if r == neg and p == pos)
    fn = sum(1 for r, p in pairs if r == pos and p == neg)
    tn = sum(1 for r, p in pairs if r == neg and p == neg)
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = (
        None
        if precision is None or recall is None or (precision + recall) == 0.0
        else 2.0 * precision * recall / (precision + recall)
    )
    return {
        "n_binary": len(pairs),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positive_rate": safe_div(fp, fp + tn),
        "false_negative_rate": safe_div(fn, fn + tp),
    }


def agreement_report(human_vals, llm_vals, categories, pos=None, neg=None):
    n = len(human_vals)
    report = {
        "n": n,
        "percent_agreement": safe_div(sum(1 for h, l in zip(human_vals, llm_vals) if h == l), n),
        "cohens_kappa": cohens_kappa(human_vals, llm_vals),
        "gwets_ac1": gwets_ac1(human_vals, llm_vals, categories),
        "human_counts": dict(Counter(human_vals)),
        "llm_counts": dict(Counter(llm_vals)),
    }
    if pos is not None and neg is not None:
        report["binary_vs_human"] = binary_metrics(human_vals, llm_vals, pos, neg)
    return report


def compare_ratings(human_csv, llm_csv, manifest_path, output_json):
    manifest = read_json(manifest_path)
    items = manifest["items"]
    human_rows = {r["candidate_id"]: r for r in read_csv(human_csv)}
    llm_rows = {r["candidate_id"]: r for r in read_csv(llm_csv)}
    require(len(human_rows) == len(items), "Human CSV row count does not match sample manifest")
    require(set(human_rows) == set(items), "Human CSV IDs do not match sample manifest")
    ids = sorted(items)
    for cid in ids:
        require(cid in llm_rows, f"Missing LLM rating for {cid}")
        h = human_rows[cid]
        l = llm_rows[cid]
        require(h["pair_sha256"] == items[cid]["pair_sha256"], f"Human pair checksum mismatch: {cid}")
        require(l["pair_sha256"] == items[cid]["pair_sha256"], f"LLM pair checksum mismatch: {cid}")
        for c in DIRECT_CHECKS:
            require(h[c] in ("yes", "no", "uncertain"), f"Invalid human {c} for {cid}")
            require(l[c] in ("yes", "no", "uncertain"), f"Invalid LLM {c} for {cid}")
        for k in LABEL_FIELDS:
            require(h[k] in ("0", "1", "uncertain"), f"Invalid human {k} for {cid}")
            require(l[k] in ("0", "1", "uncertain"), f"Invalid LLM {k} for {cid}")
    h_all_five = []
    l_all_five = []
    h_dec = []
    l_dec = []
    for cid in ids:
        h = human_rows[cid]
        l = llm_rows[cid]
        target = items[cid]["target_labels"]
        ha = h.get("all_five_supported", "")
        if ha == "":
            ha = derive_all_five(target, h)
        require(ha in ("yes", "no", "uncertain"), f"Invalid human all_five_supported for {cid}")
        hd = h.get("decision", "")
        if hd == "":
            hd = derive_decision(h, ha)
        require(hd in ("accept", "reject"), f"Invalid human decision for {cid}")
        la = l["all_five_supported"]
        ld = l["decision"]
        require(la in ("yes", "no", "uncertain"), f"Invalid LLM all_five_supported for {cid}")
        require(ld in ("accept", "reject"), f"Invalid LLM decision for {cid}")
        h_all_five.append(ha)
        l_all_five.append(la)
        h_dec.append(hd)
        l_dec.append(ld)
    exact_label_match = sum(
        1
        for cid in ids
        if all(human_rows[cid][k] == llm_rows[cid][k] for k in LABEL_FIELDS)
    )
    report = {
        "n": len(ids),
        "human_csv": str(human_csv),
        "human_sha256": sha(human_csv),
        "llm_csv": str(llm_csv),
        "llm_sha256": sha(llm_csv),
        "manifest_sha256": sha(manifest_path),
        "decision": agreement_report(h_dec, l_dec, ["accept", "reject"], "accept", "reject"),
        "checks": {
            "all_five_supported": agreement_report(
                h_all_five, l_all_five, ["yes", "no", "uncertain"], "yes", "no"
            ),
            **{
                c: agreement_report(
                    [human_rows[cid][c] for cid in ids],
                    [llm_rows[cid][c] for cid in ids],
                    ["yes", "no", "uncertain"],
                    "yes",
                    "no",
                )
                for c in DIRECT_CHECKS
            },
        },
        "labels": {
            k: agreement_report(
                [human_rows[cid]["reviewed_" + k] for cid in ids],
                [llm_rows[cid]["reviewed_" + k] for cid in ids],
                ["0", "1", "uncertain"],
                "1",
                "0",
            )
            for k in LABELS
        },
        "exact_five_label_agreement": safe_div(exact_label_match, len(ids)),
    }
    write_json(output_json, report)
    print(json.dumps(report, indent=2))


def main():
    _, out = paths()
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("sample")
    sp.add_argument("--template", type=Path, default=out / "review/review_template.csv")
    sp.add_argument("--output", type=Path, default=out / "review/human_audit_sample.csv")
    sp.add_argument("--manifest", type=Path, default=out / "review/human_audit_manifest.json")
    sp.add_argument("--n", type=int, default=200)
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--stratify", choices=["none", "role", "stratum"], default="stratum")
    sp.add_argument("--include-targets", action="store_true")
    cp = sub.add_parser("compare")
    cp.add_argument("--human", type=Path, required=True)
    cp.add_argument("--llm", type=Path, default=out / "review/llm_decisions.csv")
    cp.add_argument("--manifest", type=Path, default=out / "review/human_audit_manifest.json")
    cp.add_argument("--output", type=Path, default=out / "review/irr_report.json")
    args = parser.parse_args()
    if args.cmd == "sample":
        create_sample(
            args.template.resolve(),
            args.output.resolve(),
            args.manifest.resolve(),
            args.n,
            args.seed,
            args.stratify,
            args.include_targets,
        )
    else:
        compare_ratings(
            args.human.resolve(),
            args.llm.resolve(),
            args.manifest.resolve(),
            args.output.resolve(),
        )


if __name__ == "__main__":
    main()
