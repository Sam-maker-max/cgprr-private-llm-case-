"""Text utilities: tokenising, Roman-script Hindi/Bengali normalisation, entity and number parsing."""
from __future__ import annotations

import re
from dataclasses import dataclass

CURRENT_SESSION = "2026-27"

# Roman-script Hindi / Bengali -> canonical English retrieval terms.
# Built from the pilot's failure list; extend from real chat logs (C2, approach 1).
LEXICON: dict[str, str] = {
    # Hindi
    "kitna": "how much", "kitni": "how much", "kitne": "how much", "kya": "what",
    "fees": "fee", "phees": "fee", "shulk": "fee", "kharcha": "cost", "kharch": "cost",
    "saal": "years", "sal": "years", "varsh": "years",
    "chhatravas": "hostel", "chatravas": "hostel", "chhatrawas": "hostel",
    "jamanat": "security deposit", "zamanat": "security deposit", "jama": "deposit",
    "padhai": "tuition", "rajya": "state", "sarkari": "state", "bandh": "bond", "baand": "bond",
    # Bengali
    "koto": "how much", "kato": "how much", "kotto": "how much", "taka": "amount rupees",
    "bochor": "years", "bochhor": "years", "bachar": "years", "khoroch": "cost", "khorch": "cost",
    "porashona": "tuition", "chhatrabas": "hostel", "chatrabas": "hostel",
    "poschimbongo": "west bengal", "paschimbanga": "west bengal", "bangla": "bengal",
}
HI_MARKERS = {"kitna", "kitni", "kitne", "hai", "ka", "ki", "ke", "mein", "kya", "saal", "kharcha", "me"}
BN_MARKERS = {"koto", "kato", "kotto", "er", "taka", "bochor", "bochhor", "khoroch", "te", "e", "poschimbongo"}

STOP = {"the", "a", "an", "of", "for", "in", "at", "is", "what", "was", "how", "to", "and", "me", "ka", "ki",
        "ke", "hai", "mein", "er", "e", "te", "kya", "much", "does", "do", "this", "that", "be"}


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:-[0-9]+)?", text.lower())


def detect_language(text: str) -> str:
    toks = set(tokenize(text))
    hi, bn = len(toks & HI_MARKERS), len(toks & BN_MARKERS)
    if max(hi, bn) == 0:
        return "en"
    return "hi" if hi >= bn else "bn"


def normalise_query(text: str) -> str:
    """Append canonical English terms for Roman Hindi/Bengali words (keeps the original words too)."""
    toks = tokenize(text)
    extra = [LEXICON[t] for t in toks if t in LEXICON]
    return " ".join(toks + extra)


# ---------------------------------------------------------------- entities
COLLEGE_ALIASES: dict[str, list[str]] = {
    "GVMC": ["gvmc", "ganga valley", "patna"],
    "SIMS": ["sims", "sundarban", "kolkata"],
    "AMC": ["amc", "aravalli", "gurugram", "gurgaon"],
    "KCMC": ["kcmc", "kalinga", "bhubaneswar"],
    "MBMC": ["mbmc", "marina bay", "chennai"],
    "VMC": ["vmc", "vindhya", "bhopal"],
}
STATE_ALIASES: dict[str, list[str]] = {
    "Haryana": ["haryana", "hariyana"],
    "West Bengal": ["west bengal", "bengal", "poschimbongo", "paschimbanga", "wb"],
    "Bihar": ["bihar"],
    "Odisha": ["odisha", "orissa"],
    "Tamil Nadu": ["tamil nadu"],
    "Madhya Pradesh": ["madhya pradesh"],
    "Kerala": ["kerala"],  # known state, no documents: must refuse, never guess
}


def _has(text: str, alias: str) -> bool:
    return re.search(rf"\b{re.escape(alias)}\b", text) is not None


def find_college(text: str) -> str | None:
    t = text.lower()
    for code, aliases in COLLEGE_ALIASES.items():
        if any(_has(t, a) for a in aliases):
            return code
    return None


def find_state(text: str) -> str | None:
    t = text.lower()
    for state, aliases in STATE_ALIASES.items():
        if any(_has(t, a) for a in aliases):
            return state
    return None


def find_session(text: str) -> str | None:
    m = re.search(r"\b(20\d\d)\s*[-/]\s*(\d\d)\b", text)
    if m:
        return f"{m.group(1)}-{m.group(2)}"
    return None


# ---------------------------------------------------------------- numbers
_NUM = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(lakhs?|lacs?|crores?)?", re.I)


@dataclass(frozen=True)
class Number:
    raw: str
    value: float


def extract_numbers(text: str) -> list[Number]:
    """All numbers in text as canonical values. '5 lakh' == '5,00,000' == 500000."""
    text = re.sub(r"\[[^\]]*\]", " ", text)  # citation brackets like [FEE-GVMC-2026-27] carry no claims
    out: list[Number] = []
    for m in _NUM.finditer(text):
        digits = m.group(1).replace(",", "").rstrip(".")
        if not digits:
            continue
        v = float(digits)
        unit = (m.group(2) or "").lower()
        if unit.startswith(("lakh", "lac")):
            v *= 1e5
        elif unit.startswith("crore"):
            v *= 1e7
        out.append(Number(m.group(0).strip(), v))
    return out


def format_inr(n: int) -> str:
    """Indian digit grouping: 1140000 -> '11,40,000'."""
    s = str(int(n))
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    parts = []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    if head:
        parts.insert(0, head)
    return ",".join(parts) + "," + tail
