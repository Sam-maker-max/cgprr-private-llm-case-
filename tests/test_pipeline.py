"""Retrieval, refusal and matcher tests."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402

from cgprr import data_gen  # noqa: E402
from cgprr.answer import HallucinatingGenerator, Pipeline  # noqa: E402
from cgprr.matcher import BANNED_WORDS_IN_EXPLANATION, Matcher, eligibility  # noqa: E402
from cgprr.retrieval import Filters  # noqa: E402


@pytest.fixture(scope="module")
def docs() -> list[dict]:
    return data_gen.build_docs()


@pytest.fixture(scope="module")
def pipe(docs: list[dict]) -> Pipeline:
    return Pipeline(docs)


def test_superseded_document_is_never_indexed(pipe: Pipeline) -> None:
    assert all(c.doc_id != "FEE-AMC-2026-27-V1" for c in pipe.retriever.chunks)


def test_session_filter_excludes_other_year(pipe: Pipeline) -> None:
    hits = pipe.retriever.search("GVMC fee", Filters("2025-26", "GVMC", "Bihar"))
    assert hits and all(c.meta["session"] in ("2025-26", None) for c, _ in hits)


def test_roman_bengali_question_answers_from_right_doc(pipe: Pipeline) -> None:
    a = pipe.ask("SIMS Kolkata er hostel fee koto 2025-26 e?")
    assert not a.refused and a.citations == ["FEE-SIMS-2025-26"] and "96,000" in a.text


def test_incident_1_haryana_bond_not_bengal(pipe: Pipeline) -> None:
    a = pipe.ask("Bond for the private college in Gurugram, 2026-27")
    assert a.citations == ["BOND-HR-2026-27"] and "10,00,000" in a.text and "5,00,000" not in a.text


@pytest.mark.parametrize("q", ["What is the tuition fee at AIIMS New Delhi?", "What will the GVMC fee be in 2027-28?",
                               "What is the bond amount in Kerala?", "NRI quota fee at SIMS Kolkata 2026-27?"])
def test_unanswerable_questions_are_refused(pipe: Pipeline, q: str) -> None:
    assert pipe.ask(q).refused


def test_hallucinated_figure_never_reaches_user(docs: list[dict]) -> None:
    p = Pipeline(docs, generator=HallucinatingGenerator(every=1))
    a = p.ask("What is the bond amount for private medical colleges in Haryana?")
    assert a.draft_guard is not None and not a.draft_guard.ok
    assert "10,00,000" in a.text and "500,000" not in a.text


def test_maternity_gap_does_not_change_score() -> None:
    resumes, jobs = data_gen.build_resumes(), data_gen.JOBS
    m = Matcher(resumes)
    r = resumes[0]
    assert r["gaps"][0]["reason"] == "maternity leave"
    assert m.score(r, jobs[0]) == m.score({**r, "gaps": []}, jobs[0])


def test_explanations_never_mention_gaps_or_gender() -> None:
    resumes = data_gen.build_resumes()
    jobs = [{**j, "skill_list": j["skills"].split()} for j in data_gen.JOBS]
    m = Matcher(resumes)
    for job in jobs:
        for x in m.rank(resumes, job):
            assert not any(w in x.explanation.lower() for w in BANNED_WORDS_IN_EXPLANATION)


def test_ineligible_ranked_below_all_eligible() -> None:
    resumes = data_gen.build_resumes()
    job = {**data_gen.JOBS[0], "skill_list": []}
    ranked = Matcher(resumes).rank(resumes, job)
    flags = [x.eligible for x in ranked]
    assert flags == sorted(flags, reverse=True)
    assert all(eligibility(next(r for r in resumes if r["resume_id"] == x.resume_id), job)[0] == x.eligible for x in ranked)
