import time
import json
import re
from core import (
    LABELS,
    config,
    digest,
    load_split,
    paths,
    process_lock,
    read_json,
    require,
    sha,
    write_json,
)
from prepare import check_plan
from prompts import messages, instructions


def jobs(pairs):
    for p in pairs:
        for draw in range(config()["generation"]["per_pair"]):
            yield {
                "id": f'{p["id"]}_{draw}',
                "pair": p,
                "draw": draw,
                "seed": 420000 + p["index"] * 2 + draw,
            }


def inspect(raw, truncated=False):
    if truncated:
        return "truncated", None
    try:
        value = json.loads(raw)
        require(
            isinstance(value, dict)
            and set(value) == {"response"}
            and isinstance(value["response"], str),
            "schema",
        )
    except (ValueError, TypeError):
        return "format", None
    text = value["response"].strip()
    if not 3 <= len(text.split()) <= 120:
        return "length", text
    if any(
        label.replace("_", " ") in text.casefold() or label in text.casefold() for label in LABELS
    ):
        return "rubric_echo", text
    if re.search(
        r"^(here (?:is|are)|example\s*[ab12]|(?:expert tutor|peer tutor|student|tutor)\s*:)",
        text,
        re.I,
    ):
        return "preamble", text
    return "review_required", text


def fingerprint(job, sources, out):
    p = job["pair"]
    prompt = messages(p, sources[p["a"]], sources[p["b"]], job["draw"])
    return {
        "id": job["id"],
        "pair_id": p["id"],
        "draw": job["draw"],
        "seed": job["seed"],
        "run_sha256": sha(out / "RUN_LOCK.json"),
        "plan_sha256": sha(out / "PLAN_LOCK.json"),
        "prompt_sha256": digest(json.dumps(prompt, ensure_ascii=False)),
    }


def verify_record(record, job, sources, out):
    require(
        all(record.get(k) == v for k, v in fingerprint(job, sources, out).items()),
        "Foreign or modified candidate",
    )
    status, text = inspect(record["raw"], record["truncated"])
    require(
        record["raw_sha256"] == digest(record["raw"])
        and record["text"] == text
        and record["status"] == status,
        "Candidate drift",
    )


def main():
    project, out = paths()
    ss, pp = check_plan(out)
    load_split(project, "train")
    sources = {r["parent_id"]: r for r in ss}
    cfg = config()["generation"]
    generator = config()["models"]["generator"]
    model_id = generator["repo_id"]
    revision = generator["revision"]
    with process_lock(out / "generate.lock"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

        require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA BF16 required")
        tokenizer = AutoTokenizer.from_pretrained(
            model_id, revision=revision, local_files_only=True
        )
        model = (
            AutoModelForCausalLM.from_pretrained(
                model_id,
                revision=revision,
                local_files_only=True,
                torch_dtype=torch.bfloat16,
                attn_implementation="sdpa",
            )
            .cuda()
            .eval()
        )
        eos = model.generation_config.eos_token_id
        eos_ids = eos if isinstance(eos, list) else [eos]
        for j in jobs(pp):
            dest = out / "generation" / (j["id"] + ".json")
            if dest.exists():
                verify_record(read_json(dest), j, sources, out)
                continue
            p = j["pair"]
            prompt = messages(p, sources[p["a"]], sources[p["b"]], j["draw"])
            ids = tokenizer.apply_chat_template(
                prompt, add_generation_prompt=True, return_tensors="pt"
            ).cuda()
            require(
                ids.shape[1] <= cfg["max_input_tokens"], "Prompt too long; do not truncate sources"
            )
            set_seed(j["seed"])
            start = time.perf_counter()
            with torch.inference_mode():
                output = model.generate(
                    ids,
                    attention_mask=torch.ones_like(ids),
                    do_sample=True,
                    max_new_tokens=cfg["max_new_tokens"],
                    temperature=cfg["temperature"],
                    top_p=cfg["top_p"],
                    top_k=cfg["top_k"],
                    eos_token_id=eos,
                    pad_token_id=tokenizer.eos_token_id,
                )
            tokens = output[0, ids.shape[1] :]
            truncated = len(tokens) >= cfg["max_new_tokens"] and int(tokens[-1]) not in eos_ids
            raw = tokenizer.decode(tokens, skip_special_tokens=True).strip()
            status, text = inspect(raw, truncated)
            write_json(
                dest,
                {
                    **fingerprint(j, sources, out),
                    "raw": raw,
                    "raw_sha256": digest(raw),
                    "text": text,
                    "truncated": truncated,
                    "status": status,
                    "genes": instructions(p, j["draw"]),
                    "input_tokens": int(ids.shape[1]),
                    "output_tokens": len(tokens),
                    "seconds": time.perf_counter() - start,
                },
            )
            print(j["id"], status, flush=True)
