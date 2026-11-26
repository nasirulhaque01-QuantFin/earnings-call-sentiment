"""Transcript parsing: sectioning, boilerplate removal, and sentence splitting.

Earnings calls have a rigid two-part structure:

* **Management Discussion (MD)** -- scripted prepared remarks read by the CEO
  and CFO. Heavily lawyered, and therefore relatively uninformative.
* **Question & Answer (QA)** -- unscripted exchanges with sell-side analysts.
  Prior work (e.g. Matsumoto, Pronk & Roelofsen 2011) finds the unscripted
  portion carries most of the incremental information.

Scoring the two sections separately is therefore a first-order design choice,
not a refinement, and this module exists to make that split reliable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Sequence

# ---------------------------------------------------------------------------
# Regular expressions
# ---------------------------------------------------------------------------

# The operator's hand-off to the Q&A session. Wording varies by transcription
# vendor and by year, so the pattern is deliberately permissive.
_QA_OPEN = re.compile(
    r"(we\s+will\s+now\s+(begin|open|move\s+to)\s+the\s+(question|q\s*&\s*a)"
    r"|(begin|open|start)\w*\s+the\s+question[-\s]and[-\s]answer"
    r"|question[-\s]and[-\s]answer\s+session"
    r"|(the\s+)?floor\s+is\s+now\s+open\s+for\s+questions"
    r"|we\s+are\s+now\s+ready\s+to\s+(begin|take)\s+the\s+q\s*&\s*a"
    r"|(we'?ll|we\s+will)\s+now\s+take\s+(your\s+)?questions"
    r"|\[?operator\s+instructions\]?)",
    re.IGNORECASE,
)

# Safe-harbour / forward-looking-statement disclaimers. These are near-identical
# across firms and quarters and are dense in LM "uncertainty" and "litigious"
# words, so leaving them in mechanically biases the dictionary measures.
_SAFE_HARBOR = re.compile(
    r"(forward[-\s]looking\s+statements?"
    r"|private\s+securities\s+litigation\s+reform\s+act"
    r"|safe\s+harbor"
    r"|risk\s+factors\s+(section|described|discussed)"
    r"|(reconciliation|reconciliations)\s+of\s+(these\s+)?non[-\s]gaap"
    r"|actual\s+results\s+(may|could)\s+differ\s+materially)",
    re.IGNORECASE,
)

_OPERATOR = re.compile(r"^\s*(operator|moderator|coordinator)\b", re.IGNORECASE)

# Sentence-boundary detection. We protect the abbreviation classes that are
# pervasive in financial speech and that a naive `[.!?]` split would shatter.
# NOTE: fiscal-period tokens (Q1..Q4, FY, CY) are deliberately NOT protected.
# "...grew 12% in Q3." ends a sentence far more often than "Q3." abbreviates
# anything, and protecting them silently welded adjacent sentences together.
_ABBREV = [
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st",
    "inc", "corp", "co", "ltd", "llc", "lp", "plc", "gmbh", "nv", "ag",
    "u.s", "u.k", "u.s.a", "e.g", "i.e", "etc", "vs", "approx", "est",
    "fig", "vol", "no",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
]
_ABBREV_RE = re.compile(
    r"\b(" + "|".join(re.escape(a) for a in _ABBREV) + r")\.", re.IGNORECASE
)
_DECIMAL_RE = re.compile(r"(\d)\.(\d)")
_INITIAL_RE = re.compile(r"\b([A-Z])\.")
_ELLIPSIS_RE = re.compile(r"\.\.\.")

# Split on terminal punctuation only when the next sentence actually starts:
# an upper-case letter, a digit, a quote or an opening bracket. This stops the
# splitter firing inside "no. 1" style residue while still catching "...in Q3. We".
_SENT_SPLIT = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[A-Z0-9])")

_WS = re.compile(r"\s+")


@dataclass
class ParsedCall:
    """A transcript decomposed into its analytically relevant pieces."""

    md_text: str = ""
    qa_text: str = ""
    md_sentences: list[str] = field(default_factory=list)
    qa_sentences: list[str] = field(default_factory=list)
    n_turns: int = 0
    n_qa_turns: int = 0
    split_method: str = "none"

    @property
    def all_sentences(self) -> list[str]:
        return self.md_sentences + self.qa_sentences

    @property
    def n_words(self) -> int:
        return len(self.md_text.split()) + len(self.qa_text.split())


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------

def normalise_whitespace(text: str) -> str:
    """Collapse runs of whitespace and normalise smart punctuation."""
    text = text.replace(" ", " ").replace("’", "'").replace("‘", "'")
    text = text.replace("“", '"').replace("”", '"')
    text = text.replace("–", "-").replace("—", "-")
    return _WS.sub(" ", text).strip()


def is_boilerplate(sentence: str, drop_safe_harbor: bool = True) -> bool:
    """True if a sentence is legal/procedural boilerplate rather than content."""
    if drop_safe_harbor and _SAFE_HARBOR.search(sentence):
        return True
    low = sentence.lower()
    if low.startswith(("operator", "[operator", "(operator")):
        return True
    # Pure procedural instructions carry no tone.
    if "press star" in low or "press the star" in low or "star one" in low:
        return True
    if "webcast" in low and "replay" in low:
        return True
    return False


# ---------------------------------------------------------------------------
# Sentence splitting
# ---------------------------------------------------------------------------

def split_sentences(text: str, min_words: int = 5, max_words: int = 120,
                    drop_safe_harbor: bool = True) -> list[str]:
    """Split raw transcript text into clean, scoreable sentences.

    The masking trick below (protect -> split -> unmask) is what keeps
    "$1.5 billion", "U.S. GAAP", "Q3." and "Mr. Cook" from being torn apart,
    which matters a great deal because FinBERT is a *sentence* classifier: a
    fragment scores very differently from the clause it came from.
    """
    if not text:
        return []
    t = normalise_whitespace(text)

    # --- protect ---------------------------------------------------------
    t = _ELLIPSIS_RE.sub("<ELL>", t)
    t = _DECIMAL_RE.sub(r"\1<DEC>\2", t)
    t = _ABBREV_RE.sub(lambda m: m.group(1) + "<ABB>", t)
    t = _INITIAL_RE.sub(r"\1<INI>", t)

    parts = _SENT_SPLIT.split(t)

    # --- unmask and filter ----------------------------------------------
    out: list[str] = []
    for p in parts:
        s = (p.replace("<ELL>", "...")
              .replace("<DEC>", ".")
              .replace("<ABB>", ".")
              .replace("<INI>", ".")
              .strip())
        if not s:
            continue
        n = len(s.split())
        if n < min_words:
            continue
        if n > max_words:
            # Very long "sentences" are almost always missing punctuation in the
            # source. Chop on clause boundaries so FinBERT still sees coherent
            # units rather than a 400-word run-on it would silently truncate.
            for chunk in _chunk_long(s, max_words):
                if (len(chunk.split()) >= min_words
                        and not is_boilerplate(chunk, drop_safe_harbor)):
                    out.append(chunk)
            continue
        if is_boilerplate(s, drop_safe_harbor):
            continue
        out.append(s)
    return out


def _chunk_long(sentence: str, max_words: int) -> list[str]:
    """Break an over-long run-on into <= max_words pieces at clause boundaries."""
    words = sentence.split()
    chunks: list[str] = []
    cur: list[str] = []
    for w in words:
        cur.append(w)
        at_clause = w.endswith((",", ";", ":")) and len(cur) >= max_words // 2
        if at_clause or len(cur) >= max_words:
            chunks.append(" ".join(cur))
            cur = []
    if cur:
        chunks.append(" ".join(cur))
    return chunks


# ---------------------------------------------------------------------------
# Sectioning
# ---------------------------------------------------------------------------

def _turns_from_structured(structured: Sequence | None) -> list[tuple[str, str]]:
    """Normalise the dataset's ``structured_content`` into (speaker, text)."""
    turns: list[tuple[str, str]] = []
    if structured is None:
        return turns
    for item in structured:
        if isinstance(item, dict):
            spk, txt = item.get("speaker") or "", item.get("text") or ""
        else:  # numpy void / tuple decoded from a parquet struct
            try:
                spk, txt = item[0] or "", item[1] or ""
            except Exception:  # pragma: no cover - defensive
                continue
        spk, txt = str(spk).strip(), str(txt).strip()
        if txt:
            turns.append((spk, txt))
    return turns


def split_md_qa_from_turns(
    turns: Sequence[tuple[str, str]]
) -> tuple[list[tuple[str, str]], list[tuple[str, str]], str]:
    """Locate the Q&A hand-off within a list of speaker turns.

    Returns ``(md_turns, qa_turns, method)``. Cascading rules are used, and the
    method that fired is recorded so that split coverage can be audited in the
    data-quality table rather than silently assumed.

    The critical subtlety is that the operator's *opening* turn almost always
    pre-announces the Q&A ("after the speakers' remarks there will be a
    question-and-answer session. [Operator Instructions]"). Matching the cue
    naively therefore cuts at turn 0 and assigns the entire call to Q&A. Every
    rule below is anchored past the opening turn for exactly that reason.
    """
    n = len(turns)
    op_idx = [i for i, (spk, _) in enumerate(turns) if _OPERATOR.match(spk)]

    # Rule 1: an operator turn *after the introduction* opens the Q&A. This is
    # the hand-off proper, and is the case for the vast majority of calls.
    for i in op_idx:
        if i == 0:
            continue
        if _QA_OPEN.search(turns[i][1]):
            return list(turns[:i]), list(turns[i + 1:]), "operator_cue"

    # Rule 2: the operator speaks at least twice but the second appearance
    # carries no recognisable cue -- it is still the hand-off by convention.
    if len(op_idx) >= 2:
        cut = op_idx[1]
        return list(turns[:cut]), list(turns[cut + 1:]), "operator_second"

    # Rule 3: no operator structure. Look for the cue in any non-opening turn.
    for i in range(1, n):
        if _QA_OPEN.search(turns[i][1]):
            return list(turns[:i]), list(turns[i + 1:]), "text_cue"

    return list(turns), [], "unsplit"


def parse_call(content: str | None, structured: Sequence | None = None,
               *, min_sentence_words: int = 5, max_sentence_words: int = 120,
               drop_operator_turns: bool = True,
               drop_safe_harbor: bool = True) -> ParsedCall:
    """Parse one earnings call into MD/QA text and sentence lists."""
    turns = _turns_from_structured(structured)

    if turns:
        md_turns, qa_turns, method = split_md_qa_from_turns(turns)
        if drop_operator_turns:
            md_turns = [t for t in md_turns if not _OPERATOR.match(t[0])]
            qa_turns = [t for t in qa_turns if not _OPERATOR.match(t[0])]
        md_text = " ".join(t[1] for t in md_turns)
        qa_text = " ".join(t[1] for t in qa_turns)
        n_turns, n_qa = len(turns), len(qa_turns)
    else:
        # No speaker structure: split the raw string on the Q&A cue instead.
        # The opening operator paragraph also mentions the Q&A, so we take the
        # first cue that still leaves a plausible prepared-remarks section.
        text = normalise_whitespace(content or "")
        floor = int(0.15 * len(text))
        md_text, qa_text, method = text, "", "unsplit"
        for m in _QA_OPEN.finditer(text):
            if m.start() >= floor:
                md_text, qa_text, method = text[: m.start()], text[m.end():], "raw_cue"
                break
        n_turns = n_qa = 0

    kw = dict(min_words=min_sentence_words, max_words=max_sentence_words,
              drop_safe_harbor=drop_safe_harbor)
    return ParsedCall(
        md_text=md_text,
        qa_text=qa_text,
        md_sentences=split_sentences(md_text, **kw),
        qa_sentences=split_sentences(qa_text, **kw),
        n_turns=n_turns,
        n_qa_turns=n_qa,
        split_method=method,
    )


def systematic_subsample(items: Sequence[str], cap: int) -> list[str]:
    """Evenly spaced subsample preserving document order.

    Used when a call exceeds the FinBERT sentence budget. Taking the *first* N
    sentences would score only the scripted opening and discard the Q&A, which
    would bias the tone measure in a direction correlated with call length --
    an evenly spaced draw keeps the section mix intact.
    """
    n = len(items)
    if cap <= 0 or n <= cap:
        return list(items)
    step = n / cap
    seen: set[int] = set()
    out: list[str] = []
    for i in range(cap):
        j = min(int(i * step), n - 1)
        if j not in seen:
            seen.add(j)
            out.append(items[j])
    return out
