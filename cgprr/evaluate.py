"""E2: evaluation on 40 questions -- recall@5, MRR, citation precision, numeric faithfulness, refusal accuracy."""
from __future__ import annotations

from dataclasses import dataclass

from .answer import Answer, Generator, HallucinatingGenerator, Pipeline
from .data_gen import load
from .guard import numeric_guard
from .text import detect_language, extract_numbers


@dataclass
class Metrics:
    recall5: float
    mrr: float
    citation_precision: float
    numeric_faithfulness: float
    answer_correct: float
    refusal_accuracy: float
    wrong_number_given: int
    n: int


def _cited_texts(pipe: Pipeline, ans: Answer) -> dict[str, str]:
    by_doc: dict[str, str] = {}
    for c in pipe.retriever.chunks:
        if c.doc_id in ans.retrieved_docs:
            by_doc[c.doc_id] = by_doc.get(c.doc_id, "") + " " + c.text
    return by_doc


def evaluate(pipe: Pipeline, questions: list[dict], check_draft: bool = False) -> tuple[Metrics, list[tuple[dict, Answer]]]:
    rec, rr, cp, nf, corr, refusal_ok, wrong = [], [], [], [], [], [], 0
    rows = []
    for q in questions:
        a = pipe.ask(q["question"])
        rows.append((q, a))
        gold = set(q["gold_docs"])
        if q["answerable"]:
            top5 = a.retrieved_docs[:5]
            rec.append(len(gold & set(top5)) / len(gold))
            rr.append(next((1 / (i + 1) for i, d in enumerate(a.retrieved_docs) if d in gold), 0.0))
        refusal_ok.append(a.refused != q["answerable"])
        if not a.refused:
            cp.append(len(set(a.citations) & gold) / max(1, len(a.citations)))
            text = a.draft if check_draft else a.text
            nf.append(numeric_guard(text, _cited_texts(pipe, a)).ok)
            got = {n.value for n in extract_numbers(a.text)}
            ok = all(v in got for v in q["gold_values"]) and bool(q["gold_values"])
            corr.append(ok)
            wrong += int(not ok)
    avg = lambda xs: sum(xs) / len(xs) if xs else float("nan")  # noqa: E731
    return Metrics(avg(rec), avg(rr), avg(cp), avg(nf), avg(corr), avg(refusal_ok), wrong, len(questions)), rows


def print_table(title: str, results: list[tuple[str, Metrics]]) -> None:
    print(f"\n{title}")
    hdr = f"{'configuration':<34}{'recall@5':>9}{'MRR':>7}{'cite P':>8}{'num-faith':>10}{'correct':>9}{'refusal acc':>12}{'wrong #':>8}"
    print(hdr)
    print("-" * len(hdr))
    for name, m in results:
        print(f"{name:<34}{m.recall5:>9.3f}{m.mrr:>7.3f}{m.citation_precision:>8.3f}{m.numeric_faithfulness:>10.3f}"
              f"{m.answer_correct:>9.3f}{m.refusal_accuracy:>12.3f}{m.wrong_number_given:>8d}")


def run(verbose: bool = True) -> Metrics:
    docs, qs = load("docs"), load("questions")
    langs = [detect_language(q["question"]) for q in qs]
    print(f"Questions: {len(qs)} | answerable {sum(q['answerable'] for q in qs)} | unanswerable "
          f"{sum(not q['answerable'] for q in qs)} | Roman Hindi {langs.count('hi')} | Roman Bengali {langs.count('bn')}")
    main, rows = evaluate(Pipeline(docs), qs)
    print_table("E2 main result (hybrid BM25 + dense, RRF, metadata filters, numeric guard)", [("hybrid + filters + guard", main)])

    ablations = [
        ("BM25 only, filters", Pipeline(docs, mode="bm25")),
        ("dense only, filters", Pipeline(docs, mode="dense")),
        ("hybrid, no Roman-script lexicon", Pipeline(docs, normalise=False)),
        ("hybrid, NO metadata filters", Pipeline(docs, use_filters=False)),
        ("BM25 only, NO filters, no lexicon", Pipeline(docs, mode="bm25", use_filters=False, normalise=False)),
    ]
    print_table("Retrieval ablations (C2 evidence; answer layer unchanged)", [(n, evaluate(p, qs)[0]) for n, p in ablations])

    hp = Pipeline(docs, generator=HallucinatingGenerator(every=3))
    pre, _ = evaluate(hp, qs, check_draft=True)
    post, _ = evaluate(Pipeline(docs, generator=HallucinatingGenerator(every=3)), qs)
    print_table("Numeric-guard stress test: generator corrupts every 3rd figure (like the pilot's INR 10 lakh -> 5 lakh)",
                [("drafts BEFORE guard", pre), ("answers AFTER guard + rewrite", post)])

    if verbose:
        print("\nPer-question errors (main configuration):")
        for q, a in rows:
            bad_refusal = a.refused == q["answerable"]
            if bad_refusal:
                print(f"  [{'missed answer' if q['answerable'] else 'answered unanswerable'}] {q['question']}\n      -> {a.reason}")
        print("\nKNOWN FAILURE I could not fix (by design): the Bengali 'total cost over 4.5 years' question.\n"
              "  The answer (4.5 x INR 11,40,000 = INR 51,30,000) is derivable from the notice, but the number\n"
              "  51,30,000 is printed nowhere, so the verbatim numeric guard must block it. Fix with two more weeks:\n"
              "  a deterministic calculator tool whose outputs carry provenance (inputs + formula + cited rows), and a\n"
              "  guard that whitelists tool-derived numbers. I did not let the generator do arithmetic, on purpose.")
    return main


if __name__ == "__main__":
    run()
