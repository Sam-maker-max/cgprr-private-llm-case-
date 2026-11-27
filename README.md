# CGPRR case, Part E: grounded Q&A + Hirrx matcher (CPU-only prototype)

**Run everything (one command, ~10 s on a laptop CPU):**

```bash
pip install -r requirements.txt && python run_demo.py
```

Repository: `docs/` holds the design note (PDF) and the calculations workbook; `python calculations/calc.py` re-creates
the workbook from its inputs, so the plan can be re-run when one number (VRAM, traffic, price) changes.

`run_demo.py` regenerates the synthetic data, replays the two pilot incidents, prints the E2 metrics table, ranks 30 resumes
for 5 jobs with explanations and a fairness report, and runs 22 unit tests. Python 3.10+. No network, no paid API, no GPU.

| Part | Where | What it does |
|---|---|---|
| E1 | `cgprr/retrieval.py`, `cgprr/answer.py`, `cgprr/guard.py` | 27 docs (12 fee notices = 6 colleges x 2 sessions, 4 bond rules, 1 superseded draft, 10 noise). Table rows become chunks that carry college, state and session. BM25 + dense vectors fused with RRF, with hard filters on session, college and state. Answers cite doc IDs and refuse when the figure is not printed in an official source. The numeric guard blocks any number that is not in a *cited* chunk, then rewrites once from the extractive path or refuses. |
| E2 | `cgprr/evaluate.py`, `data/questions.jsonl` | 40 questions (16 in Roman Hindi or Bengali, 10 unanswerable). Reports recall@5, MRR, citation precision, numeric faithfulness, answer correctness and refusal accuracy. Also prints retrieval ablations and a guard stress test with a generator that corrupts figures. |
| E3 | `cgprr/matcher.py` | Rule-based eligibility, then a score (skills similarity + capped experience + ICU/teaching) and a two-line template explanation. Selection-rate ratio for the top 10 on a synthetic group attribute and on "top college". A maternity-gap invariance check compares against a pilot-style gap penalty. |
| E4 | `tests/` | Guard tests (lakh vs digit forms, uncited source, Incident 1, citation IDs), retrieval/refusal tests, matcher tests. |

**What is real:** BM25, RRF fusion, metadata filtering, retiring superseded documents, table-row chunking,
Roman-script normalisation, the numeric guard, the refusal logic, all metrics, eligibility rules, the fairness metric
and the invariance test. **What is stubbed:** (1) the *generator* is extractive and copies the label and figure of the
cited row into a template in English, Hindi or Bengali. It sits behind a `Generator` interface, so a local model of
8B or less (for example via llama.cpp) can replace it, and the guard checks that model in exactly the same way.
(2) The *dense encoder* defaults to character n-gram TF-IDF plus SVD (LSA), so it runs offline. Set `CGPRR_DENSE=st`
to use `paraphrase-multilingual-MiniLM-L12-v2` if sentence-transformers is installed. (3) There is no OCR; the
documents are already text. (4) The eligibility rules are illustrative, not actual NMC norms.

**Read the numbers honestly.** The synthetic set is small and clean, so the main row is close to perfect. What
carries information is the *differences*. Removing the metadata filters drops MRR from 0.983 to 0.853 (the
Incident 1 mechanism). Removing the Roman-script lexicon costs MRR. The guard lifts numeric faithfulness from 0.724
in corrupted drafts to 1.000 in served answers. **Known failure (not fixed, on purpose):** the Bengali question
"total cost over 4.5 years" is derivable (4.5 x 11,40,000 = 51,30,000), but that number is printed nowhere, so the
guard must refuse it. Fixing it needs a calculator tool whose outputs carry provenance; letting the model do
arithmetic is not a fix. The per-job fairness rows rest on fewer than 10 eligible candidates, so they are flagged
`REVIEW`/`n<5` and should not be over-read. The aggregate ratio is the meaningful one.

**With two more weeks:** (1) a real local model (Qwen-class 7–8B, 4-bit, llama.cpp) behind the same guard, with
the measured block rate; (2) a provenance-carrying calculator for totals and multi-year sums; (3) a 500-question
golden set from real (anonymised) chat logs with transliteration noise, plus a cross-encoder re-ranker (bge-reranker-v2-m3)
measured against RRF; (4) OCR (PaddleOCR/Tesseract) and table extraction for scanned gazettes, with a
human check for every number entered into the fee table; (5) structured resume extraction and exposure-parity metrics
with bootstrap confidence intervals; (6) a DPDP erasure path covering every store, plus a test that the vectors are gone.
