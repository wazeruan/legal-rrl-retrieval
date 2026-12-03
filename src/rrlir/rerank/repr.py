"""Text representations of documents and queries for the LLM rerankers.

Two representations, both bounded by a whitespace-token budget:

* ``raw_repr``: the first ``budget`` tokens of the document text.
* ``role_repr``: role-structured text. For each role in ``role_order`` that occurs in
  the document, one block ``[<TAG>] <text>`` where the text is that role's sentences in
  document order. Tags are readable names (see ``TAG_NAMES``); unknown labels are used
  as their own tag.

Budget allocation for ``role_repr`` (``allocate_budget``), counting the tag as one token:

1. Each present role ``r`` needs ``need_r = 1 + (tokens of its sentences)``.
2. Equal share: every unsatisfied role gets ``remaining // (number of unsatisfied roles)``.
3. Roles whose need is at most their share are satisfied at their need; the surplus they
   leave is returned to the pool and shared equally among the remaining roles (water-filling).
4. Repeat until no role is satisfied by the share, then give the final shares.
5. Leftover tokens (fewer than the number of unsatisfied roles) go one each to unsatisfied
   roles in ``role_order`` order.

Within a role the first allocated tokens are kept. The total never exceeds the budget.
If none of the ``role_order`` roles occurs in the document, ``role_repr`` falls back to
``raw_repr``.

Example: budget 12 and roles needing 2, 10 and 10 tokens. The equal share is 4, so the
first role is satisfied at 2. The surplus 2 is shared between the other two: 5 and 5.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence

from rrlir.config import RerankCfg
from rrlir.types import Document

TAG_NAMES: dict[str, str] = {
    "FAC": "FACTS",
    "ISSUE": "ISSUE",
    "RATIO": "RATIO",
    "ANALYSIS": "ANALYSIS",
    "STA": "STATUTE",
    "PRE_RELIED": "PRECEDENT_RELIED",
    "PRE_NOT_RELIED": "PRECEDENT_NOT_RELIED",
    "RPC": "RULING",
    "RLC": "LOWER_COURT_RULING",
    "ARG_PETITIONER": "PETITIONER_ARGUMENT",
    "ARG_RESPONDENT": "RESPONDENT_ARGUMENT",
    "PREAMBLE": "PREAMBLE",
    "NONE": "OTHER",
}


def role_tag(label: str) -> str:
    """Readable tag for a rhetorical role label; unknown labels are returned unchanged."""
    return TAG_NAMES.get(label, label)


def _doc_text(doc: Document) -> str:
    return doc.text or " ".join(doc.sentences or [])


def raw_repr(doc: Document, budget: int) -> str:
    """First ``budget`` whitespace tokens of the document text (sentences joined if text is absent)."""
    if budget < 0:
        raise ValueError("budget must be >= 0")
    return " ".join(_doc_text(doc).split()[:budget])


def allocate_budget(needs: Sequence[int], budget: int) -> list[int]:
    """Split ``budget`` tokens over roles with token needs ``needs`` (water-filling, see module doc).

    Returns one allocation per role, in the same order. Allocations never exceed their need,
    and they sum to at most ``budget``.
    """
    if budget < 0 or any(n < 0 for n in needs):
        raise ValueError("budget and needs must be >= 0")
    n = len(needs)
    alloc = [0] * n
    active = list(range(n))
    remaining = budget
    while active and remaining > 0:
        share = remaining // len(active)
        if share == 0:
            break
        satisfied = [i for i in active if needs[i] - alloc[i] <= share]
        if satisfied:
            for i in satisfied:
                remaining -= needs[i] - alloc[i]
                alloc[i] = needs[i]
            active = [i for i in active if i not in satisfied]
        else:
            for i in active:
                alloc[i] += share
            remaining -= share * len(active)
    for i in range(n):  # leftover (< number of active roles) in role order
        if remaining <= 0:
            break
        if alloc[i] < needs[i]:
            alloc[i] += 1
            remaining -= 1
    return alloc


def role_repr(sentences: Sequence[str], roles: Sequence[str], role_order: Iterable[str], budget: int) -> str:
    """Role-structured representation within ``budget`` whitespace tokens (tags included)."""
    if len(sentences) != len(roles):
        raise ValueError(f"{len(roles)} roles for {len(sentences)} sentences")
    if budget < 0:
        raise ValueError("budget must be >= 0")
    order = list(dict.fromkeys(role_order))
    occurring = set(roles)
    present = [r for r in order if r in occurring]
    if not present:
        return raw_repr(Document(doc_id="", text=" ".join(sentences)), budget)
    by_role: dict[str, list[str]] = {r: [] for r in present}
    for sentence, role in zip(sentences, roles):
        if role in by_role:
            by_role[role].append(sentence)
    texts = {r: " ".join(by_role[r]).split() for r in present}
    needs = [1 + len(texts[r]) for r in present]
    alloc = allocate_budget(needs, budget)
    blocks = []
    for role, tokens in zip(present, alloc):
        if tokens <= 0:
            continue
        blocks.append(" ".join([f"[{role_tag(role)}]", *texts[role][: tokens - 1]]))
    return "\n".join(blocks)


def represent(doc: Document, cfg: RerankCfg) -> str:
    """Representation of a corpus document or a query, as configured by ``cfg.representation``."""
    if cfg.representation == "roles" and doc.roles is not None and doc.sentences is not None:
        return role_repr(doc.sentences, doc.roles, cfg.role_order, cfg.token_budget)
    return raw_repr(doc, cfg.token_budget)
