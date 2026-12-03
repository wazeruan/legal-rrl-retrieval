"""Hand-written few-shot examples for the LLM rhetorical-role tagger.

Each entry is an (original sentence, role) pair covering every default label. The
sentences are written for this project and are not taken from any dataset.
"""
from __future__ import annotations

from collections.abc import Sequence

EXAMPLES: list[tuple[str, str]] = [
    ("Coram: Hon'ble Mr. Justice P. L. Mehta and Hon'ble Ms. Justice N. Dutta.", "PREAMBLE"),
    ("Criminal Appeal No. 412 of 2011, between Sunil Rathi, appellant, and the State of Haryana, respondent.", "PREAMBLE"),
    ("The landlord let out the shop to the tenant in 1987 at a monthly rent of Rs. 800.", "FAC"),
    ("On the morning of the 14th, the victim left home to visit her brother and never returned.", "FAC"),
    ("The Sessions Judge had acquitted the accused, but the Division Bench reversed that finding.", "RLC"),
    ("The appellate tribunal held that the transfer order was premature and quashed it.", "RLC"),
    ("The question before us is whether a tenant can claim statutory protection after the notice to quit expired.", "ISSUE"),
    ("What remains to be decided is whether the delay in lodging the complaint is fatal to the prosecution.", "ISSUE"),
    ("Learned counsel for the appellant urged that the sanction order was passed without application of mind.", "ARG_PETITIONER"),
    ("The complainant's advocate argued that the tenant had admitted the arrears in writing.", "ARG_PETITIONER"),
    ("Counsel appearing for the corporation maintained that the tender conditions were binding on the bidder.", "ARG_RESPONDENT"),
    ("The State's advocate contended that the witnesses were consistent on the time of the assault.", "ARG_RESPONDENT"),
    ("Having gone through the cross-examination, we find the eyewitness reliable in material particulars.", "ANALYSIS"),
    ("The tribunal's reasoning on the valuation report does not withstand scrutiny when read with the site plan.", "ANALYSIS"),
    ("Under Section 17 of the Transfer of Property Act, a lease exceeding one year must be registered.", "STA"),
    ("Rule 9 of the attachment rules prescribes the manner in which movable property is to be seized.", "STA"),
    ("We respectfully follow the view taken by the Constitution Bench in Union of India v. Azad Singh (1998) 2 SCC 77.", "PRE_RELIED"),
    ("The principle laid down in Mehta Builders v. Sharma (2005) 4 SCC 210 governs this case.", "PRE_RELIED"),
    ("The decision in Gopal Das v. Ranjit Kaur was distinguished on facts and is not applicable here.", "PRE_NOT_RELIED"),
    ("The reliance placed on Ibrahim v. State of Kerala is misplaced, as that case turned on a different statute.", "PRE_NOT_RELIED"),
    ("A transferee who takes possession with knowledge of an earlier agreement cannot plead bona fide purchase.", "RATIO"),
    ("Delay in lodging a complaint is not by itself fatal where the explanation offered is plausible and consistent.", "RATIO"),
    ("The revision petition is dismissed with costs of rupees five thousand.", "RPC"),
    ("The conviction is set aside and the accused stands acquitted of all charges.", "RPC"),
    ("Page 7 of 14", "NONE"),
    ("Certified copy of this order to be supplied to the parties as per the rules.", "NONE"),
]


def select_examples(labels: Sequence[str], n: int) -> list[tuple[str, str]]:
    """Pick ``n`` examples whose label is in ``labels``, deterministically.

    Round-robin over labels (in the order they first appear in EXAMPLES), so a small
    ``n`` still covers as many distinct labels as possible. ``n <= 0`` returns none.
    """
    if n <= 0:
        return []
    active = set(labels)
    buckets: dict[str, list[tuple[str, str]]] = {}
    for sentence, label in EXAMPLES:
        if label in active:
            buckets.setdefault(label, []).append((sentence, label))
    out: list[tuple[str, str]] = []
    pos = {label: 0 for label in buckets}
    while len(out) < n and any(pos[label] < len(items) for label, items in buckets.items()):
        for label, items in buckets.items():
            if pos[label] < len(items) and len(out) < n:
                out.append(items[pos[label]])
                pos[label] += 1
    return out
