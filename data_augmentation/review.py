from collections import Counter, defaultdict
import json
from core import (
    LABELS,
    check_run,
    config,
    digest,
    immutable_json,
    load_split,
    normalized,
    paths,
    process_lock,
    read_csv,
    read_json,
    require,
    sha,
    write_csv,
    write_json,
)
from prepare import check_plan
from generate import jobs, verify_record

CHECKS = [
    "all_five_supported",
    "role_correct",
    "natural_message",
    "facts_math_valid",
    "new_situation",
]
FIXED = [
    "candidate_id",
    "pair_sha256",
    "role",
    "parent_a",
    "parent_b",
    "source_a",
    "source_b",
    "candidate_response",
    "target_labels",
]


def collect(out):
    ss, pp = check_plan(out)
    sources = {r["parent_id"]: r for r in ss}
    project, _ = paths()
    originals = {normalized(r["response"]) for r in load_split(project, "train")}
    records = []
    missing = []
    for j in jobs(pp):
        path = out / "generation" / (j["id"] + ".json")
        if not path.exists():
            missing.append(j["id"])
            continue
        r = read_json(path)
        verify_record(r, j, sources, out)
        status = r["status"]
        if status == "review_required" and normalized(r["text"]) in originals:
            status = "train_duplicate"
        records.append(
            {
                "job": j,
                "record": r,
                "status": status,
                "path": path.relative_to(out).as_posix(),
                "sha256": sha(path),
            }
        )

    vectors = defaultdict(set)
    for x in records:
        if x["status"] == "review_required":
            p = x["job"]["pair"]
            vectors[(p["role"], normalized(x["record"]["text"]))].add(tuple(p["labels"]))
    seen = set()
    for x in records:
        if x["status"] != "review_required":
            continue
        p = x["job"]["pair"]
        key = (p["role"], normalized(x["record"]["text"]))
        if len(vectors[key]) > 1:
            x["status"] = "conflicting_duplicate"
        elif key in seen:
            x["status"] = "generated_duplicate"
        else:
            seen.add(key)
    return sources, records, missing


def template(sources, records):
    rows = []
    for x in records:
        if x["status"] != "review_required":
            continue
        j = x["job"]
        p = j["pair"]
        a = sources[p["a"]]
        b = sources[p["b"]]
        r = {
            "candidate_id": j["id"],
            "role": p["role"],
            "parent_a": p["a"],
            "parent_b": p["b"],
            "source_a": a["response"],
            "source_b": b["response"],
            "candidate_response": x["record"]["text"],
            "target_labels": json.dumps(p["labels"]),
        }
        r["pair_sha256"] = digest(json.dumps(r, sort_keys=True, ensure_ascii=False))
        r.update(decision="", reviewer_type="", reviewer="", reason="")
        r.update({k: "" for k in CHECKS})
        r.update({"reviewed_" + k: "" for k in LABELS})
        rows.append(r)
    return rows


def validate(template_rows, decisions):
    require(len(template_rows) == len(decisions), "Every candidate needs an explicit decision")
    dd = {r["candidate_id"]: r for r in decisions}
    require(len(dd) == len(decisions), "Duplicate review IDs")
    accepted = set()
    for t in template_rows:
        require(t["candidate_id"] in dd, "Missing review ID")
        d = dd[t["candidate_id"]]
        require(all(d.get(k) == t[k] for k in FIXED), "Immutable candidate altered")
        require(d["decision"] in ["accept", "reject"], "Explicit decision required")
        require(d["reviewer_type"] in ["assisted", "human"], "Reviewer type required")
        require(d["reviewer"].strip() and d["reason"].strip(), "Reviewer and reason required")
        require(all(d[k] in ["yes", "no", "uncertain"] for k in CHECKS), "Complete rubric required")
        require(
            all(d["reviewed_" + k] in ["0", "1", "uncertain"] for k in LABELS),
            "All five observed labels required",
        )
        if d["decision"] == "accept":
            require(all(d[k] == "yes" for k in CHECKS), "Accepted row failed rubric")
            require(
                [d["reviewed_" + k] for k in LABELS]
                == list(map(str, json.loads(t["target_labels"]))),
                "Wrong full label vector",
            )
            accepted.add(t["candidate_id"])
    return accepted


def export_review():
    _, out = paths()
    sources, records, missing = collect(out)
    folder = out / "review"
    rows = template(sources, records)
    write_csv(
        folder / "review_template.csv",
        rows,
        fields=list(rows[0])
        if rows
        else FIXED
        + ["decision", "reviewer_type", "reviewer", "reason"]
        + CHECKS
        + ["reviewed_" + k for k in LABELS],
    )
    write_json(
        folder / "accounting.json",
        {
            "present": len(records),
            "missing": missing,
            "planned": len(records) + len(missing),
            "statuses": dict(Counter(x["status"] for x in records)),
            "semantic_review_required": len(rows),
        },
    )
    if not missing:
        immutable_json(folder / "GENERATION_LOCK.json", {x["path"]: x["sha256"] for x in records})
    print("Candidates requiring direct review:", len(rows), "Missing:", len(missing))


def finalize(decisions_path):
    _, out = paths()
    sources, records, missing = collect(out)
    require(not missing, "Generation incomplete; resume same run")
    require(
        read_json(out / "review/GENERATION_LOCK.json") == {x["path"]: x["sha256"] for x in records},
        "Generation changed after export",
    )
    decisions = read_csv(decisions_path)
    accepted = validate(template(sources, records), decisions)
    selected = []

    for x in records:
        if x["job"]["id"] not in accepted:
            continue
        j = x["job"]
        p = j["pair"]
        a = sources[p["a"]]
        b = sources[p["b"]]
        replay = a if j["draw"] % 2 == 0 else b
        selected.append(
            {
                "id": j["id"],
                "response": x["record"]["text"],
                "labels": p["labels"],
                "recorded_role": a["role"],
                "role": p["role"],
                "parent_a": p["a"],
                "parent_b": p["b"],
                "replay_parent": replay["parent_id"],
                "stratum": p["stratum"],
            }
        )
    require(
        len(selected) >= config()["selection"]["minimum_accepted"],
        f"Accepted {len(selected)} candidates. At least 2048 are required.",
    )
    selected = selected[: config()["selection"]["maximum_accepted"]]
    with process_lock(out / "finalize.lock"):
        immutable_json(out / "decisions.json", decisions)
        immutable_json(out / "selected.json", selected)
        immutable_json(
            out / "SELECTION_LOCK.json",
            {
                "decisions": sha(out / "decisions.json"),
                "selected": sha(out / "selected.json"),
                "generation": sha(out / "review/GENERATION_LOCK.json"),
                "run": sha(out / "RUN_LOCK.json"),
            },
        )
        immutable_json(
            out / "selection_summary.json",
            {
                "accepted_before_cap": len(accepted),
                "full_dose": len(selected),
                "small_dose": 2048,
                "target_full_dose": 8192,
                "shortfall": max(0, 8192 - len(selected)),
                "positive_labels": {
                    k: sum(s["labels"][i] for s in selected) for i, k in enumerate(LABELS)
                },
                "reviewer_types": dict(Counter(d["reviewer_type"] for d in decisions)),
                "label_source": "reviewed_generation_targets",
            },
        )


def load_selected(out):
    check_run(out)
    lock = read_json(out / "SELECTION_LOCK.json")
    require(
        lock
        == {
            "decisions": sha(out / "decisions.json"),
            "selected": sha(out / "selected.json"),
            "generation": sha(out / "review/GENERATION_LOCK.json"),
            "run": sha(out / "RUN_LOCK.json"),
        },
        "Review selection drift",
    )
    for n, h in read_json(out / "review/GENERATION_LOCK.json").items():
        require(sha(out / n) == h, "Generation changed")
    return read_json(out / "selected.json")
