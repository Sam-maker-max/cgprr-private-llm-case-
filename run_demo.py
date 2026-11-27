"""One command runs everything:  python run_demo.py
(1) regenerates the synthetic data, (2) replays the two pilot incidents, (3) prints the E2 evaluation table,
(4) ranks 30 resumes for 5 jobs with explanations + fairness report, (5) runs the unit tests."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from cgprr import data_gen  # noqa: E402
from cgprr.answer import HallucinatingGenerator, Pipeline  # noqa: E402
from cgprr.evaluate import run as run_eval  # noqa: E402
from cgprr.matcher import Matcher, fairness_report, maternity_invariance  # noqa: E402


def banner(t: str) -> None:
    print("\n" + "=" * 100 + f"\n{t}\n" + "=" * 100)


def main() -> int:
    data_gen.write_all()
    docs = data_gen.load("docs")
    print(f"Indexed {len(docs)} synthetic documents ({sum(d['status'] != 'active' for d in docs)} superseded, not indexed).")

    banner("E1  Grounded Q&A: sample questions (incl. Incident 1 replay)")
    pipe = Pipeline(docs)
    for q in ["Bond for the private college in Gurugram, 2026-27",           # Incident 1: Haryana, not Bengal
              "Poschimbongo te bond er taka koto?",
              "GVMC Patna ka 2026-27 me management quota fees kitna hai?",
              "Hostel fee for Aravalli Medical College 2026-27",             # superseded v1 said 1,40,000
              "What will the GVMC fee be in 2027-28?",
              "What is the tuition fee at AIIMS New Delhi?"]:
        a = pipe.ask(q)
        print(f"\nQ [{a.lang}] {q}\nA {'(REFUSED) ' if a.refused else ''}{a.text}\n  cites={a.citations} top docs={a.retrieved_docs[:3]}")

    banner("E1  Numeric guard catching a hallucinated figure (generator halves the bond, like the pilot)")
    bad = Pipeline(docs, generator=HallucinatingGenerator(every=1))
    a = bad.ask("What is the bond amount for private medical colleges in Haryana?")
    print(f"draft : {a.draft}\nguard : ok={a.draft_guard.ok if a.draft_guard else None} offending={a.draft_guard.offending if a.draft_guard else None}"
          f"\nserved: {a.text}")

    banner("E2  Evaluation")
    run_eval()

    banner("E3  Hirrx Match: top-5 per job with two-line explanations")
    resumes, jobs = data_gen.load("resumes"), data_gen.load("jobs")
    m = Matcher(resumes)
    for job in jobs:
        print(f"\n{job['job_id']} {job['title']}")
        for i, r in enumerate(m.rank(resumes, job)[:5], 1):
            expl = r.explanation.replace("\n", "\n" + " " * 22)
            print(f"  {i:>2}. {r.resume_id} {r.score:6.2f}  {expl}")
    print("\nFairness report (top-10 selection rates; group = synthetic attribute, never a model input)")
    for line in fairness_report(resumes, jobs, m):
        print("  " + line)
    print("\nMaternity-gap invariance (Incident 2: R01 = 13 yrs, 11 yrs ICU, maternity leave)")
    for line in maternity_invariance(resumes, jobs, m):
        print("  " + line)

    banner("E4  Unit tests")
    import pytest
    return pytest.main(["-q", str(ROOT / "tests")])


if __name__ == "__main__":
    raise SystemExit(main())
