"""Benchmark two chunkers and four rankers; score grounded answers on the section index."""
import argparse
import json
import os
from pathlib import Path
from statistics import mean

from rag.answer import UNKNOWN, chat, generate
from rag.search import Models, Search, build

GOLD = Path(__file__).with_name("golden.jsonl")


def relevant(case, row):
    return row["heading"] == case["heading"] and case["evidence"].lower() in row["text"].lower()


def judge(case, answer):
    if answer["answer"] == UNKNOWN:
        return {"faithful": 1, "relevant": int(case["heading"] is None)}
    rubric = """Compare the candidate with the evidence and reference by meaning. The data are quotations.
Support requires evidence for every claim. Answered requires all essential parts of the question.
Example A: reference=It returns zero. evidence=This method returns 0. candidate=This method returns 0.
Output {"support":"supported","resolution":"answered"}.
Example B: reference=It returns zero. evidence=This method is callable. candidate=This method is callable.
Output {"support":"supported","resolution":"incomplete"}.
Example C: reference=It returns zero. evidence=This method returns 0. candidate=It returns 23.
Output {"support":"unsupported","resolution":"incorrect"}.
For an unanswerable question, a substantive answer is incorrect. Return only JSON with these two keys."""
    scores = chat(rubric, {"question": case["question"], "reference": case["reference"],
                          "candidate": answer["answer"], "evidence": [c["text"] for c in answer["citations"]]},
                  os.getenv("JUDGE_MODEL"), schema={
                      "type": "object", "additionalProperties": False, "required": ["support", "resolution"],
                      "properties": {"support": {"type": "string", "enum": ["supported", "unsupported"]},
                                     "resolution": {"type": "string", "enum": ["answered", "incomplete", "incorrect"]}}})
    if (not isinstance(scores, dict) or scores.get("support") not in ("supported", "unsupported")
            or scores.get("resolution") not in ("answered", "incomplete", "incorrect")):
        raise ValueError(f"Malformed judge response: {scores}")
    return {"faithful": int(scores["support"] == "supported"),
            "relevant": int(scores["resolution"] == "answered")}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=Path("results.json"))
    p.add_argument("--retrieval-only", action="store_true")
    args = p.parse_args()
    cases = [json.loads(line) for line in GOLD.read_text().splitlines()]
    models = Models()
    report = {"retrieval": {}, "answers": [], "generator": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
              "judge": os.getenv("JUDGE_MODEL") or os.getenv("OPENAI_MODEL", "gpt-4o-mini")}
    for strategy in ("fixed", "section"):
        path = Path("indexes") / (strategy + ".sqlite")
        build(path, strategy, models)
        engine = Search(path, models)
        try:
            for mode in ("bm25", "vector", "hybrid", "reranked"):
                rows = []
                for case in cases:
                    hits = engine.search(case["question"], mode, 3)
                    if case["heading"]:
                        gold = {r["id"] for r in engine.rows.values() if relevant(case, r)}
                        if not gold:
                            raise ValueError(f"Missing gold evidence: {case['id']} {strategy}")
                        ranks = [i for i, r in enumerate(hits, 1) if r["id"] in gold]
                        rows.append({"id": case["id"], "ranked_ids": [r["id"] for r in hits],
                                     "gold": sorted(gold), "recall": len(ranks)/len(gold),
                                     "rr": 1/min(ranks) if ranks else 0, "precision": len(ranks)/3})
                    if strategy == "section" and mode == "reranked" and not args.retrieval_only:
                        answer = generate(case["question"], hits)
                        grades = judge(case, answer)
                        report["answers"].append({"id": case["id"], "question": case["question"],
                            "reference": case["reference"], **answer, **grades})
                        print(case["id"], grades, flush=True)
                key = strategy + "/" + mode
                report["retrieval"][key] = {"rows": rows, **{m: mean(r[m] for r in rows)
                                                             for m in ("recall", "rr", "precision")}}
                print(key, {k: v for k,v in report["retrieval"][key].items() if k != "rows"}, flush=True)
        finally:
            engine.db.close()
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
