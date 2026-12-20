"""Stage 2: score a saved run. Never calls the system under test.

    python -m eval.judge seeded --run RUN [--classifier ollama:qwen2.5:7b]
    python -m eval.judge pairwise --run A --against B|human --judge SPEC [--reference]

seeded    matches findings to the known bugs (bench/match.py). Free-text systems
          need --classifier, which labels each comment first (eval/classify.py).
pairwise  asks a judge model "which comment is better, A or B?" for each case,
          twice with the positions swapped; disagreeing verdicts count as ties.
          --against human compares with the human comment. --reference shows the
          judge the human comment as an example (not with --against human).

Results go under the run's directory: judged/seeded__<classifier>.json and
pairwise/<other>__<judge>__<ref|noref>.json, each with the hash of the outputs
it scored. Model replies are cached in .jsonl files next to them, so an
interrupted judge resumes and a second judge is a new file.
"""

import argparse
import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bench.match import score
from review.findings import Finding

from . import classify
from .generate import RUNS_DIR, now, read_jsonl, write_json
from .suites import Case, file_sha256, load_suite, order_key
from .systems import StopRun, chat_info, make_chat, slug

PAIR_SYSTEM = (
    "You compare two code-review comments written about the same change. Decide which "
    "would help the author more: it is correct about the code, points at a real problem "
    "or a real improvement, and makes clear what to do. A comment that only repeats or "
    "restates the code is not useful, and length is not a merit. If they are equally "
    "useful or equally useless, answer tie. Give a one-sentence reason, then the verdict."
)
PAIR_SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string"},
        "verdict": {"type": "string", "enum": ["A", "B", "tie"]},
    },
    "required": ["reason", "verdict"],
    "additionalProperties": False,
}
NO_COMMENT = "(The reviewer left no comment.)"


def sha256_text(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


class Run:
    """A generated run: its manifest, outputs and suite cases."""

    def __init__(self, run_id: str, runs_dir: Path = RUNS_DIR):
        self.id, self.dir = run_id, runs_dir / run_id
        if not (self.dir / "manifest.json").exists():
            raise SystemExit(f"Error: no run {run_id!r} in {runs_dir}.")
        self.manifest = json.loads((self.dir / "manifest.json").read_text())
        self.rows = {r["case_id"]: r for r in read_jsonl(self.dir / "outputs.jsonl")}
        suite = self.manifest["suite"]
        cases = load_suite(suite["name"], suite.get("split") or "visible")
        self.cases: dict[str, Case] = {c.id: c for c in cases if c.id in self.rows}
        self.outputs_sha256 = file_sha256(self.dir / "outputs.jsonl")

    @property
    def system(self) -> dict:
        return self.manifest["system"]


# --- seeded -----------------------------------------------------------------------


def label_findings(run: Run, chat, cache_path: Path, log=print) -> dict:
    """Classifier labels for every free-text finding, keyed (case_id, index); cached."""
    labels = {(r["case_id"], r["index"]): r for r in read_jsonl(cache_path)}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "a") as f:
        for case_id, row in run.rows.items():
            for i, finding in enumerate(row["findings"]):
                if (case_id, i) in labels or not classify.needs_label(finding):
                    continue
                label = classify.label_finding(chat, run.cases[case_id].diff, finding)
                labels[case_id, i] = {"case_id": case_id, "index": i, **label}
                f.write(json.dumps(labels[case_id, i], ensure_ascii=True) + "\n")
                f.flush()
                log(f"  {case_id}[{i}] -> {label['category']} line {label['line']}")
    return labels


def score_case(case: Case, row: dict, findings: list[dict]) -> dict:
    found = [Finding(**f) for f in findings]
    result = score(found, case.bugs)
    return {
        "case_id": case.id,
        "kind": case.kind,
        "category": case.category,
        "status": row["status"],
        "n_findings": len(found),
        "n_comments": len(row["findings"]),  # before dropping comments that claim no bug
        "hits": result.hits,
        "matched": result.matched,
        "false_positives": result.false_positives,
        "location_only": result.location_only,
        "fp_categories": [found[i].category for i in result.unmatched],
    }


def judge_seeded(run: Run, chat=None, classifier: dict | None = None, log=print) -> Path:
    """`classifier` is chat_info() of the model behind `chat`."""
    if run.manifest["suite"]["name"] != "seeded":
        raise SystemExit(f"Error: {run.id} is not a seeded run.")
    free_text = run.system.get("free_text", False)
    if free_text and chat is None:
        raise SystemExit(f"Error: {run.system['name']} writes free text; pass --classifier.")
    name = slug(classifier["spec"]) if free_text else "structured"
    labels = {}
    if free_text:
        labels = label_findings(run, chat, run.dir / "classified" / f"{name}.jsonl", log)

    cases, unlabelled = [], 0
    for case_id, row in run.rows.items():
        case, findings = run.cases[case_id], []
        for i, finding in enumerate(row["findings"]):
            label = labels.get((case_id, i))
            if label is not None:
                unlabelled += label["category"] is None
                if label["category"] == "none":
                    continue  # claims none of the bugs, so it can't be a false one
                finding = classify.apply_label(finding, label, case.diff)
            findings.append(finding)
        cases.append(score_case(case, row, findings))

    out = run.dir / "judged" / f"seeded__{name}.json"
    out.parent.mkdir(exist_ok=True)
    write_json(
        out,
        {
            "run_id": run.id,
            "kind": "seeded",
            "judged": now(),
            "outputs_sha256": run.outputs_sha256,
            "classifier": classifier if free_text else None,
            "classifier_prompt_sha256": sha256_text(classify.SYSTEM, classify.SCHEMA)
            if free_text
            else None,
            "classifier_unparsed": unlabelled,
            "cases": cases,
        },
    )
    return out


# --- pairwise ---------------------------------------------------------------------


def pair_prompt(diff: str, a: str, b: str, reference: str | None) -> str:
    parts = [f"Change:\n```diff\n{diff}\n```"]
    if reference is not None:
        parts.append(
            "A human reviewer's comment on this change, as one example of a useful "
            f"comment (a good comment may say something else):\n{reference}"
        )
    parts += [f"Comment A:\n{a or NO_COMMENT}", f"Comment B:\n{b or NO_COMMENT}"]
    return "\n\n".join(parts)


def ask(chat, prompt: str) -> dict:
    """{verdict: A|B|tie|None, reason}; None if the reply couldn't be parsed."""
    try:
        raw = chat.complete(PAIR_SYSTEM, prompt, PAIR_SCHEMA).text
        data = json.loads(raw)
        verdict = data["verdict"] if data.get("verdict") in ("A", "B", "tie") else None
        return {"verdict": verdict, "reason": str(data.get("reason", ""))}
    except StopRun:  # a usage limit stops the run; nothing is cached, so it resumes later
        raise
    except Exception as exc:  # counted as unparsed, never guessed
        return {"verdict": None, "reason": f"unparsed: {' '.join(str(exc).split())[:200]}"}


def combine(first: str | None, second: str | None) -> str | None:
    """Outcome for the run under test (A in the first order, B in the second)."""
    if first is None or second is None:
        return None
    a_first = {"A": "win", "B": "loss", "tie": "tie"}[first]
    a_second = {"B": "win", "A": "loss", "tie": "tie"}[second]
    return a_first if a_first == a_second else "tie"


def judge_pair(case: Case, text_a: str, text_b: str, chat, reference: bool) -> dict:
    ref = case.reference if reference else None
    first = ask(chat, pair_prompt(case.diff, text_a, text_b, ref))
    second = ask(chat, pair_prompt(case.diff, text_b, text_a, ref))
    outcome = combine(first["verdict"], second["verdict"])
    return {
        "case_id": case.id,
        "outcome": outcome,
        "excluded": None if outcome else "judge reply unparsed",
        "first": first,
        "second": second,
    }


def judge_pairwise(
    run: Run,
    against: str,
    chat,
    judge: dict,
    reference: bool = False,
    runs_dir: Path = RUNS_DIR,
    log=print,
    limit: int | None = None,
    workers: int = 1,
) -> Path:
    """Judge `run` against `against` case by case; cached, so a rerun asks only what's missing.

    limit takes the first N cases of the suite's fixed shuffle, so every system is judged
    on the same N hunks. workers > 1 asks the judge that many cases at a time.
    """
    if run.manifest["suite"]["name"] == "seeded":
        raise SystemExit("Error: pairwise judging is for the real-comment suites.")
    if against == "human" and reference:
        raise SystemExit("Error: --reference shows the human comment; it can't also be B.")
    other = None if against == "human" else Run(against, runs_dir)
    if other and other.manifest["suite"]["name"] != run.manifest["suite"]["name"]:
        raise SystemExit(f"Error: {run.id} and {against} are on different suites.")

    name = f"{against}__{slug(judge['spec'])}__{'ref' if reference else 'noref'}"
    cache_path = run.dir / "pairwise" / f"{name}.jsonl"
    cache_path.parent.mkdir(exist_ok=True)
    done = {r["case_id"]: r for r in read_jsonl(cache_path)}
    case_ids = [c for c in run.rows if other is None or c in other.rows]
    if limit:  # the same N for every system, kept in output order
        keep = set(sorted(case_ids, key=order_key)[:limit])
        case_ids = [c for c in case_ids if c in keep]
    todo = [c for c in case_ids if c not in done]
    lock = threading.Lock()

    def one(case_id: str) -> dict:
        case, row_a = run.cases[case_id], run.rows[case_id]
        row_b = other.rows[case_id] if other else {"status": "ok", "text": case.reference}
        if row_a["status"] != "ok" or row_b["status"] != "ok":
            side = "A" if row_a["status"] != "ok" else "B"
            result = {
                "case_id": case_id,
                "outcome": None,
                "excluded": f"generation {row_a['status'] if side == 'A' else row_b['status']}"
                f" ({side})",
            }
        else:
            result = judge_pair(case, row_a["text"], row_b["text"], chat, reference)
        with lock:
            done[case_id] = result
            f.write(json.dumps(result, ensure_ascii=True) + "\n")
            f.flush()
            log(
                f"[{len(done)}/{len(case_ids)}] {case_id} {result['outcome'] or result['excluded']}"
            )
        return result

    with open(cache_path, "a") as f, ThreadPoolExecutor(max(1, workers)) as pool:
        for _ in pool.map(one, todo):  # re-raises the first failure, e.g. a usage limit
            pass

    out = cache_path.with_suffix(".json")
    write_json(
        out,
        {
            "run_id": run.id,
            "kind": "pairwise",
            "against": against,
            "judged": now(),
            "outputs_sha256": run.outputs_sha256,
            "against_outputs_sha256": other.outputs_sha256 if other else None,
            "judge": judge,
            "judge_prompt_sha256": sha256_text(PAIR_SYSTEM, PAIR_SCHEMA),
            "reference": reference,
            "limit": limit,
            "cases": [done[c] for c in case_ids],
        },
    )
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    sub = parser.add_subparsers(dest="mode", required=True)
    seeded = sub.add_parser("seeded")
    seeded.add_argument("--run", required=True)
    seeded.add_argument("--classifier", help="model spec, e.g. ollama:qwen2.5:7b")
    pair = sub.add_parser("pairwise")
    pair.add_argument("--run", required=True)
    pair.add_argument("--against", required=True, help="another run id, or human")
    pair.add_argument("--judge", required=True, help="model spec, e.g. ollama:qwen2.5:7b")
    pair.add_argument("--reference", action="store_true")
    pair.add_argument("--limit", type=int, help="judge the first N cases of the fixed shuffle")
    pair.add_argument("--workers", type=int, default=1, help="cases judged at a time")
    args = parser.parse_args(argv)

    try:
        out = _main(args)
    except StopRun as exc:
        raise SystemExit(f"Stopped: {exc}\nRun the same command again to resume.") from None
    print(f"wrote {out}")


def _main(args) -> Path:
    run = Run(args.run, args.runs_dir)
    if args.mode == "seeded":
        chat = make_chat(args.classifier) if args.classifier else None
        info = chat_info(args.classifier) if args.classifier else None
        out = judge_seeded(run, chat, info)
    else:
        chat = make_chat(args.judge)
        out = judge_pairwise(
            run,
            args.against,
            chat,
            chat_info(args.judge),
            args.reference,
            args.runs_dir,
            limit=args.limit,
            workers=args.workers,
        )
    return out


if __name__ == "__main__":
    main()
