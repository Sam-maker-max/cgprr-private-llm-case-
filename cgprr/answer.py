"""Grounded answering: route -> filtered hybrid retrieval -> draft -> numeric guard -> answer or refusal.

The generator is a pluggable interface. The default is an extractive stub (copies the figure and its label
from the cited row). A real local model (<= 8B, e.g. via llama.cpp) can implement `Generator`; the guard
does not trust it either way.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Protocol

from .guard import GuardResult, numeric_guard
from .retrieval import Chunk, Filters, HybridRetriever
from .text import (CURRENT_SESSION, detect_language, find_college, find_session, find_state,
                   normalise_query, tokenize)

REFUSAL = {
    "en": "I don't have a verified figure for this in our official sources, so I won't guess. {why} A counsellor can check it for you.",
    "hi": "Iske liye hamare official sources mein verified jaankari nahin hai, isliye main andaaza nahin lagaunga. {why} Counsellor aapke liye check kar sakte hain.",
    "bn": "Amader official source-e eta niye jachai kora tottho nei, tai ami anuman korbo na. {why} Counsellor apnar jonno dekhe dite parben.",
}
TAIL = {"en": "Please confirm on the official notice before paying anyone.",
        "hi": "Kisi ko bhi paise dene se pehle official notice zaroor dekhein.",
        "bn": "Kauke taka dewar age official notice dekhe nin."}


@dataclass
class Evidence:
    doc_id: str
    field: str
    label: str
    amount: str
    title: str
    session: str


@dataclass
class Answer:
    question: str
    lang: str
    text: str
    citations: list[str]
    refused: bool
    reason: str = ""
    retrieved_docs: list[str] = field(default_factory=list)
    draft: str = ""
    draft_guard: GuardResult | None = None


class Generator(Protocol):
    def draft(self, lang: str, evidence: list[Evidence], session_note: str) -> str: ...


class ExtractiveGenerator:
    """Stub generator: states each figure exactly as written in the cited row."""

    def draft(self, lang: str, evidence: list[Evidence], session_note: str) -> str:
        parts = []
        for e in evidence:
            who = e.title.split(" - ")[0]
            if lang == "hi":
                parts.append(f"{who}: {e.label} {e.amount} hai [{e.doc_id}].")
            elif lang == "bn":
                parts.append(f"{who}: {e.label} holo {e.amount} [{e.doc_id}].")
            else:
                parts.append(f"{who}: {e.label} is {e.amount} [{e.doc_id}].")
        return " ".join(parts) + (f" {session_note}" if session_note else "") + f" {TAIL[lang]}"


class HallucinatingGenerator(ExtractiveGenerator):
    """Test double that behaves like the pilot: every `every`-th draft halves a figure (INR 10 lakh -> 5 lakh)."""

    def __init__(self, every: int = 3) -> None:
        self.every, self.n = every, 0

    def draft(self, lang: str, evidence: list[Evidence], session_note: str) -> str:
        self.n += 1
        text = super().draft(lang, evidence, session_note)
        if self.n % self.every == 0 and evidence:
            m = re.search(r"INR ([\d,]+)", text)
            if m:
                v = int(m.group(1).replace(",", "")) // 2
                text = text.replace(m.group(0), f"INR {v:,}", 1)
        return text


UNSUPPORTED = {"rank", "cut", "cutoff", "choose", "should", "chance", "predict"}


def detect_intent(q_norm: str) -> list[str] | str:
    """Return wanted table fields, or a string naming why we cannot answer."""
    t = set(tokenize(q_norm))
    if t & UNSUPPORTED:
        return "Cut-offs, rank predictions and college choice are handled by a counsellor, not this assistant."
    if "nri" in t:
        return "NRI-quota fees are not in the notices we hold."
    if "hostel" in t:
        return ["hostel"]
    if "security" in t or "deposit" in t:
        return ["security"]
    if "bond" in t:
        return ["bond_years"] if "years" in t and "amount" not in t else ["bond_amount"]
    if "total" in t:
        return "A total needs a calculation across fee heads; the assistant only quotes figures printed in a notice."
    if t & {"fee", "tuition", "quota", "cost"}:
        if "management" in t:
            return ["tuition_mgmt"]
        if "state" in t:
            return ["tuition_state"]
        return ["tuition_state", "tuition_mgmt"]
    return "The question is not about a fee, hostel, deposit or bond figure."


class Pipeline:
    def __init__(self, docs: list[dict], generator: Generator | None = None, mode: str = "hybrid",
                 use_filters: bool = True, normalise: bool = True) -> None:
        self.retriever = HybridRetriever(docs, mode=mode)
        self.generator = generator or ExtractiveGenerator()
        self.fallback = ExtractiveGenerator()
        self.use_filters, self.normalise = use_filters, normalise
        self.college_state = {d["college"]: d["state"] for d in docs if d.get("college")}
        self.sessions = {(d.get("college") or d.get("state"), d["session"]) for d in docs
                         if d["status"] == "active" and d["session"]}

    def _refuse(self, q: str, lang: str, why: str, docs: list[str] | None = None, draft: str = "",
                g: GuardResult | None = None) -> Answer:
        return Answer(q, lang, REFUSAL[lang].format(why=why), [], True, why, docs or [], draft, g)

    def ask(self, q: str) -> Answer:
        lang = detect_language(q)
        q_norm = normalise_query(q)
        college = find_college(q)
        state = find_state(q) or (self.college_state.get(college) if college else None)
        session = find_session(q)
        session_note = ""
        if session is None:
            session = CURRENT_SESSION
            session_note = f"(No session was named, so this is for the current session {CURRENT_SESSION}.)"
        filters = Filters(session, college, state) if self.use_filters else Filters()
        hits = self.retriever.search(q, filters, k=8, normalise=self.normalise)
        docs = HybridRetriever.doc_ranking(hits)

        intent = detect_intent(q_norm)
        if isinstance(intent, str):
            return self._refuse(q, lang, intent, docs)
        needs_college = intent[0].startswith(("tuition", "hostel", "security"))
        if needs_college and not college:
            return self._refuse(q, lang, "I could not identify a college we hold notices for.", docs)
        if not needs_college and not state:
            return self._refuse(q, lang, "I could not identify a state we hold bond rules for.", docs)
        key = college if needs_college else state
        if (key, session) not in self.sessions:
            return self._refuse(q, lang, f"We hold no official notice for session {session} here.", docs)

        evidence: list[Evidence] = []
        for f in intent:
            for c, _ in hits:
                m = c.meta
                if (m["field"] == f and m["authority"] == "official" and m["session"] == session
                        and (m["college"] == college if needs_college else m["state"] == state)):
                    evidence.append(self._evidence(c))
                    break
        if len(evidence) < len(intent):
            return self._refuse(q, lang, "The figure asked for is not printed in the notices retrieved.", docs)

        cited_texts = self._cited_texts(hits)
        draft = self.generator.draft(lang, evidence, session_note)
        g = numeric_guard(draft, cited_texts)
        text = draft
        if not g.ok:  # rewrite once with the extractive generator, then re-check; otherwise block
            text = self.fallback.draft(lang, evidence, session_note)
            if not numeric_guard(text, cited_texts).ok:
                return self._refuse(q, lang, "A figure could not be verified against its source.", docs, draft, g)
        return Answer(q, lang, text, sorted({e.doc_id for e in evidence}), False, "", docs, draft, g)

    @staticmethod
    def _evidence(c: Chunk) -> Evidence:
        title, rest = c.text.split(". ", 1)
        label, amount = rest.rstrip(".").split(": ", 1)
        return Evidence(c.doc_id, c.meta["field"], label, amount, title, c.meta["session"])

    @staticmethod
    def _cited_texts(hits: list[tuple[Chunk, float]]) -> dict[str, str]:
        out: dict[str, str] = {}
        for c, _ in hits:
            out[c.doc_id] = out.get(c.doc_id, "") + " " + c.text
        return out
