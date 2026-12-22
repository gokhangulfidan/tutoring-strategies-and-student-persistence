from __future__ import annotations
import csv
import hashlib
import json
import os
import re
import unicodedata
from pathlib import Path
from contextlib import contextmanager

HERE = Path(__file__).resolve().parent
LABELS = [
    "cognitive_scaffolding",
    "affective_support",
    "metacognitive_support",
    "direct_guidance",
    "regarding_tutoring",
]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def immutable_json(path, obj):
    path = Path(path)
    if path.exists():
        require(read_json(path) == obj, f"Immutable artifact differs: {path}")
    else:
        write_json(path, obj)


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(rows[0])
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def role(value):
    if value == "Student":
        return value
    m = re.fullmatch(r"(PT|ET)\s*<\s*\d+\s*>", value)
    require(m is not None, "Unknown recorded role")
    return {"PT": "Peer Tutor", "ET": "Expert Tutor"}[m[1]]


def vector(row):
    require(all(str(row[x]) in ("0", "1") for x in LABELS), "Nonbinary label")
    return [int(row[x]) for x in LABELS]


def identity(row):
    return digest(
        json.dumps(
            {
                k: row[k]
                for k in ["annotated_row_index", "student_id", "thread_id", "role", "response"]
            },
            sort_keys=True,
            ensure_ascii=False,
        )
    )[:24]


def config():
    from settings import SETTINGS

    return SETTINGS


def source_hashes():
    return {p.name: sha(p) for p in sorted(HERE.glob("*.py"))}


def paths():
    project = Path(os.environ.get("PROJECT_ROOT", HERE.parents[1])).resolve()
    out = Path(
        os.environ.get("RUN_OUTPUT", project / "benchmark_outputs/data_augmentation")
    ).resolve()
    require(
        not out.is_relative_to(HERE.parent), "Set the output directory outside the source tree."
    )
    return project, out


def split_path(project, split):
    return project / "data/processed/chronological_split" / f"{split}_chronological.csv"


def load_split(project, split):
    require(split == "train", "Only training examples can be used for generation.")
    p = split_path(project, split)
    c = config()
    require(sha(p) == c["split_sha256"][split], f"{split} checksum mismatch")
    rows = read_csv(p)
    require(len(rows) == c["rows"][split], f"{split} cardinality mismatch")
    require(len({r["annotated_row_index"] for r in rows}) == len(rows), "Repeated row ID")
    for r in rows:
        require(r["split"] == split and r["response"].strip(), "Invalid original row")
        vector(r)
        role(r["role"])
        r["parent_id"] = identity(r)
    return rows


def check_run(out):
    lock = read_json(out / "RUN_LOCK.json")
    require(lock["code"] == source_hashes(), "Source code or settings changed since preparation.")
    return lock


@contextmanager
def process_lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as f:
        if os.name == "nt":
            import msvcrt

            f.seek(0)
            f.write(b"0")
            f.flush()
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            if os.name == "nt":
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(f, fcntl.LOCK_UN)
