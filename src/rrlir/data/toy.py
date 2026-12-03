"""Hand-written synthetic Indian-court toy dataset.

Five topics (dowry death, cheque dishonour, land acquisition, NDPS bail, probationer
termination) each have three corpus judgments with graded relevance (2, 2, 1) and one
query judgment. A sixth topic (motor accident claims) supplies five distractor judgments
whose preamble, procedural and boilerplate sentences match the queries' wording.
Each judgment is a list of (gold role, sentence) pairs. Generation is deterministic.
"""
from __future__ import annotations

from pathlib import Path

from rrlir.types import Dataset, Document
from rrlir.utils.common import write_json

Pair = tuple[str, str]

COURTS = [
    "High Court of Delhi",
    "High Court of Punjab and Haryana",
    "High Court of Madhya Pradesh",
]
JUDGES = ["R. K. Sharma", "S. P. Iyer", "A. M. Khan", "V. Desai"]
GENERIC_PETITIONER = [
    "It was submitted on behalf of the petitioner that the material on record does not establish the case beyond reasonable doubt.",
    "Counsel for the petitioner relied on K. S. Rao and submitted that the impugned order suffers from non-application of mind.",
]
GENERIC_RESPONDENT = [
    "Learned counsel for the State submitted that the findings are based on cogent evidence and require no interference.",
    "The respondent contended that the appeal raises only questions of fact already concluded by the courts below.",
]
GENERIC_RLC = [
    "The trial court convicted the accused and the High Court affirmed the findings on appeal.",
    "The lower appellate authority dismissed the revision and upheld the order passed by the Magistrate.",
]
GENERIC_RPC = [
    "The appeal is dismissed and the impugned judgment is affirmed.",
    "The petition is allowed in part and the matter is remitted for fresh consideration.",
]

# topic -> role -> sentence variants. STA and PRE_RELIED have two variants, the rest five.
BANK: dict[str, dict[str, list[str]]] = {
    "dowry": {
        "STA": [
            "The prosecution relies on Sec. 304B IPC and Sec. 498A IPC for the alleged dowry death.",
            "Section 304B IPC and Sec. 113B of the Indian Evidence Act were invoked by the trial court.",
        ],
        "PRE_RELIED": [
            "Reliance is placed on Anil Verma v. State of Bihar (2004) 5 SCC 1.",
            "The court followed Kiran Devi v. State of Rajasthan (2000) 5 SCC 207 on the presumption of abetment.",
        ],
        "FAC": [
            "The deceased bride died within seven years of marriage after repeated demands for dowry by the in-laws.",
            "She was found dead in her matrimonial home and the family alleged harassment over dowry of Rs. 2.5 lakh.",
            "Soon before her death the deceased complained to her parents that the husband and mother-in-law taunted her for dowry.",
            "The post mortem report showed unnatural death and the in-laws were arrested within a week of the complaint.",
            "Her father testified that dowry demands of Rs. 1.5 lakh and a motorcycle were made before every festival.",
        ],
        "ISSUE": [
            "Whether the death of the wife was a dowry death under Section 304B IPC attracting the presumption under the Evidence Act.",
            "Whether cruelty and harassment for dowry proximate to death were proved beyond reasonable doubt.",
            "Whether the in-laws can be convicted on the basis of the complaint and the post mortem evidence alone.",
            "Whether the presumption of abetment arises where the death occurred within seven years of marriage.",
            "Whether the conviction under Section 304B IPC is sustainable on the evidence of the parents.",
        ],
        "ANALYSIS": [
            "The court examined the testimony of the parents and found the dowry demands consistent and specific.",
            "The evidence of harassment soon before death, read with Section 113B, raises a presumption against the husband.",
            "The defence could not rebut the presumption, and the medical evidence supports unnatural death.",
            "Mere general allegations of cruelty without proximity to death would not suffice, i.e. a direct link is necessary.",
            "The witnesses were cross examined at length, but their account of dowry demands remained unshaken.",
        ],
        "RATIO": [
            "Where a bride dies unnatural death within seven years and was subjected to dowry harassment, the presumption of dowry death applies.",
            "Cruelty or harassment for dowry soon before death is the decisive link for conviction under Section 304B IPC.",
            "Proximity of dowry harassment to the death, proved by reliable parental evidence, sustains conviction for dowry death.",
            "The presumption under Section 113B is rebuttable but the accused must offer a cogent explanation of the death.",
            "Consistent parental testimony on dowry demands proximate to death establishes the offence of dowry death.",
        ],
    },
    "cheque": {
        "STA": [
            "The complaint was filed under Sec. 138 of the Negotiable Instruments Act, 1881 after the cheque was dishonoured.",
            "Section 139 of the NI Act raises a presumption that the cheque was issued for a legally enforceable debt.",
        ],
        "PRE_RELIED": [
            "Reliance was placed on Rangappa v. Mohan (2010) 11 SCC 441 on the presumption under Sec. 139.",
            "The bench followed Meera Textiles v. Anand (2001) 4 SCC 33 regarding notice under Sec. 138.",
        ],
        "FAC": [
            "The complainant supplied goods worth Rs. 3.2 lakh and received a post dated cheque from the accused company.",
            "On presentation the cheque was returned with the endorsement insufficient funds and the complainant issued a demand notice.",
            "The accused did not pay within fifteen days of the statutory notice and the complaint was filed thereafter.",
            "The accused company claimed the cheque was given only as security and not for any legally enforceable debt.",
            "Bank records confirmed dishonour of the cheque for insufficient balance, and the notice was served by registered post.",
        ],
        "ISSUE": [
            "Whether the dishonoured cheque was issued in discharge of a legally enforceable debt so as to attract Section 138 NI Act.",
            "Whether the statutory notice was duly served and the accused failed to pay within the period of fifteen days.",
            "Whether the presumption under Section 139 stands rebutted by the defence that the cheque was merely a security.",
            "Whether the complaint was maintainable against the company and its director without specific averments.",
            "Whether the notice and the complaint satisfy the limitation and procedural requirements of Section 142 NI Act.",
        ],
        "ANALYSIS": [
            "The court noted that the accused admitted the signature on the cheque, which attracts the presumption in favour of the holder.",
            "The notice sent by registered post was not returned, and service is deemed complete in law.",
            "A bare denial by the accused, i.e. a mere plausible explanation, is insufficient to rebut the statutory presumption.",
            "Director liability requires specific averments that the director was in charge of the business at the relevant time.",
            "The complaint was filed within the limitation period and the procedural requirements were met.",
        ],
        "RATIO": [
            "A cheque issued for a legally enforceable debt, when dishonoured after due statutory notice, attracts liability under Section 138.",
            "The presumption under Section 139 favours the holder, and the accused must lead evidence to rebut it on a preponderance.",
            "Failure to pay within fifteen days of a duly served notice completes the offence of cheque dishonour under the NI Act.",
            "Vicarious liability of directors arises only where the complaint specifically avers their role in the company.",
            "Dishonour of a cheque for insufficient funds, followed by non-payment after notice, establishes the offence of Section 138.",
        ],
    },
    "land": {
        "STA": [
            "The notification was issued under Section 4 and Section 6 of the Land Acquisition Act, 1894 for the public purpose of a highway.",
            "Compensation is to be determined under Section 23 of the Land Acquisition Act, 1894 on the market value on the date of notification.",
        ],
        "PRE_RELIED": [
            "Reliance was placed on Sanjay Kumar v. State of UP (2012) 6 SCC 17 on market value determination.",
            "The court followed Pushpa Devi v. Collector (2009) 3 SCC 140 on comparable sales.",
        ],
        "FAC": [
            "The State acquired two acres of agricultural land for a highway and the owners were offered compensation of Rs. 4.5 lakh per acre.",
            "The landowners claimed that the market value of the land was much higher because of nearby commercial development.",
            "The Land Acquisition Collector relied upon a few sale deeds of small plots to determine compensation for the acquired land.",
            "The notification under Section 4 was published and the award was declared after a long delay of several years.",
            "The claimants produced sale instances from adjoining villages showing market value of Rs. 12 lakh per acre.",
        ],
        "ISSUE": [
            "Whether the compensation awarded under Section 23 of the Land Acquisition Act reflects the true market value of the acquired land.",
            "Whether the reference court was justified in discarding the sale instances produced by the claimants.",
            "Whether the additional compensation and statutory interest under Section 28 and Section 34 are payable.",
            "Whether the delay in declaration of award affects the entitlement of the landowners to enhanced compensation.",
            "Whether the potential of the land for commercial use can be considered in fixing the market value.",
        ],
        "ANALYSIS": [
            "The court examined the sale deeds and found the instances from adjoining villages were genuine and comparable.",
            "Small plot sales cannot be treated as comparable where the acquired land is large, and deductions must be made.",
            "The development potential of the land, proved by nearby approvals, is a relevant factor in determining market value.",
            "Statutory interest is payable from the date of taking possession, i.e. the date of the notification under Section 4.",
            "The Collector ignored the escalation in land prices in the locality, and the award is therefore inadequate.",
        ],
        "RATIO": [
            "Compensation under Section 23 must be fixed on the market value on the date of notification, with comparable genuine sales.",
            "Sale instances from the same or adjoining locality, if genuine and proximate in time, are the best evidence of market value.",
            "Potential for commercial development, established by evidence, enhances the market value of acquired agricultural land.",
            "Statutory interest and solatium follow as a matter of right on enhanced compensation for land acquired under the Act.",
            "Market value of acquired land must reflect actual sales in the locality, with appropriate deductions for size and development.",
        ],
    },
    "bail": {
        "STA": [
            "The accused was charged under Sec. 20 and Sec. 29 of the Narcotic Drugs and Psychotropic Substances Act, 1985.",
            "The bail application was opposed under Section 37 of the NDPS Act which imposes twin conditions.",
        ],
        "PRE_RELIED": [
            "Reliance was placed on Union of India v. Rajesh Chawla (2019) 9 SCC 55 on the twin conditions of bail.",
            "The court referred to State of Kerala v. Mathew (2016) 12 SCC 88 regarding recovery quantity.",
        ],
        "FAC": [
            "The police seized 2 kg of contraband from the car of the accused at a checkpost during a routine vehicle search.",
            "The accused was arrested after the recovery and has remained in judicial custody for nearly eighteen months.",
            "The prosecution alleges the accused supplied the narcotic substance to local buyers over a period of three months.",
            "The accused claims he was merely the driver and had no knowledge of the contraband concealed in the vehicle.",
            "The trial has not commenced and seventy witnesses are yet to be examined by the prosecution in the sessions court.",
        ],
        "ISSUE": [
            "Whether the accused can be granted bail under Section 37 of the NDPS Act when commercial quantity is involved.",
            "Whether the twin conditions of reasonable grounds for believing the accused is not guilty are satisfied for bail.",
            "Whether prolonged custody and delay in trial justify bail despite the stringent provisions of the NDPS Act.",
            "Whether the accused's claim of mere presence and lack of knowledge of the contraband is tenable at the bail stage.",
            "Whether the court may examine the merits of the prosecution case while deciding a bail application under the NDPS Act.",
        ],
        "ANALYSIS": [
            "The quantity seized is commercial in nature, and the court cannot ignore the rigour of the twin conditions.",
            "Prolonged incarceration without trial is a ground for bail, read with the right to speedy trial under Article 21.",
            "The accused's role as driver, in the absence of material showing knowledge, weighs in favour of bail.",
            "At the bail stage the court only prima facie evaluates the material and does not conduct a mini trial.",
            "The recovery was from a concealed compartment, and the prosecution evidence on the recovery is consistent.",
        ],
        "RATIO": [
            "Bail under Section 37 NDPS requires satisfaction of the twin conditions and reasonable grounds to believe innocence.",
            "Long period of undertrial custody, with the trial unlikely to conclude soon, may justify bail despite NDPS restrictions.",
            "Presence in a vehicle without knowledge of concealed contraband, absent other material, supports bail under the NDPS Act.",
            "At bail stage, the court must not weigh evidence like a trial court but assess prima facie the accused's involvement.",
            "Commercial quantity bars bail unless the twin conditions are met on the material on record and the custody is prolonged.",
        ],
    },
    "service": {
        "STA": [
            "The appellant was a probationer employee governed by the Service Rules and the Industrial Disputes Act, 1947.",
            "Termination simpliciter during probation is assessed under Article 311 and the principles of natural justice.",
        ],
        "PRE_RELIED": [
            "Reliance was placed on State of Punjab v. Dalip Singh (1996) 2 SCC 79 on probationary termination.",
            "The bench followed Vijay Lal v. Union of India (2008) 4 SCC 210 on stigmatic termination.",
        ],
        "FAC": [
            "The appellant was appointed as a probationer in the department and his services were terminated within the probation period.",
            "The termination order stated that the probationer's performance was unsatisfactory without giving any reasons in detail.",
            "The employer alleged misconduct and unauthorised absence, but no departmental inquiry was held before termination.",
            "After his termination the appellant made representations, which were rejected without any hearing or explanation.",
            "The service record showed two adverse remarks, but the appellant had never been shown these remarks during probation.",
        ],
        "ISSUE": [
            "Whether the termination during probation is simpliciter or amounts to punishment casting a stigma on the employee.",
            "Whether a probationer is entitled to a reasoned order and an opportunity of hearing before termination.",
            "Whether termination without departmental inquiry on allegations of misconduct is legally sustainable.",
            "Whether the adverse remarks in the service record justify termination of the probationer without notice.",
            "Whether the rejection of representations without reasons vitiates the termination order.",
        ],
        "ANALYSIS": [
            "The order does not refer to misconduct on its face, and the stated ground is mere unsatisfactory performance.",
            "Where the order is founded on allegations of misconduct, an inquiry is mandatory, i.e. termination cannot be a camouflage.",
            "The adverse remarks were never communicated to the appellant, so they cannot form the basis of termination.",
            "A probationer has no vested right to continue, but the employer must act fairly and reasonably in terminating.",
            "The termination was founded on the adverse entries, which stigmatised the appellant without an opportunity to explain.",
        ],
        "RATIO": [
            "Termination of a probationer simpliciter is valid, but if founded on misconduct without inquiry it is punitive and void.",
            "A stigmatic termination of a probationer, based on adverse remarks not communicated, must be set aside as arbitrary.",
            "Probationers are entitled to natural justice where the termination is founded on allegations of misconduct.",
            "Where the order is in substance punitive, the employer must hold an inquiry before termination of the probationer.",
            "Unexplained termination of a probationer resting on uncommunicated adverse entries violates Article 311 principles.",
        ],
    },
    "motor": {
        "STA": [
            "The claim petition was filed under Section 166 of the Motor Vehicles Act, 1988 for compensation.",
            "Compensation is computed under the Second Schedule and the multiplier method of the Motor Vehicles Act.",
        ],
        "PRE_RELIED": [
            "Reliance was placed on Sarla Verma v. DTC (2009) 6 SCC 121 on multiplier calculation.",
            "The tribunal relied on National Insurance v. Pranay Sethi (2017) 16 SCC 680 on future prospects.",
        ],
        "FAC": [
            "The deceased pedestrian was struck by a bus on the national highway while crossing the road near a bus stop.",
            "The claimants are the widow and two minor children who depended on the income of the deceased labourer.",
            "The driver of the bus was found to be driving rashly and the police filed a charge sheet against him.",
            "The deceased was aged 34 years and earned a monthly income of Rs. 9000 from daily wage work.",
            "The insurance company contended that the driver did not possess a valid licence on the date of accident.",
        ],
        "ISSUE": [
            "Whether the accident was caused by the negligence of the driver of the bus and the claimants are entitled to compensation.",
            "Whether the income of the deceased should be assessed for the multiplier and future prospects.",
            "Whether the insurer is liable to pay when the driver allegedly held no valid licence.",
            "What is the quantum of compensation payable to the dependants under the Second Schedule.",
            "Whether interest and costs should be awarded on the compensation amount from the date of petition.",
        ],
        "ANALYSIS": [
            "The police report and eyewitness account establish rash driving, and negligence is proved on the balance of probability.",
            "The income proof of daily wage work is weak, and a notional income under the statute may be adopted.",
            "The insurer failed to prove breach of the licence condition, so the liability cannot be avoided.",
            "Applying the multiplier for the age group, the loss of dependency is computed with future prospects added.",
            "Interest at nine per cent is payable from the date of the claim petition till the realisation of compensation.",
        ],
        "RATIO": [
            "Negligent driving causing death entitles dependants to compensation under Section 166, and the owner or insurer is liable.",
            "Loss of dependency is computed by multiplier method with future prospects, subject to the Second Schedule.",
            "The insurer must prove breach of policy conditions, failing which it remains liable to satisfy the award.",
            "Compensation for death is quantified under the statutory framework, with conventional heads added as per law.",
            "Interest is payable on compensation from the date of petition, as a matter of course under the Act.",
        ],
    },
}

TOPICS = ["dowry", "cheque", "land", "bail", "service"]
DISTRACTOR_TOPIC = "motor"
QUERY_VARIANT = 3
CORPUS_VARIANTS = (0, 1, 2)
QRELS_GRADES = (2, 2, 1)


def _judgment(topic: str, pid: int, variant: int) -> list[Pair]:
    """One judgment: shared preamble and procedural sentences, topic sentences chosen by variant."""
    bank = BANK[topic]
    return [
        ("PREAMBLE", f"Crl. Appeal No. {400 + pid} of {2008 + pid % 9} arising out of the judgment of the {COURTS[pid % 3]}."),
        ("PREAMBLE", f"Hon'ble Mr. Justice {JUDGES[pid % 4]} and Hon'ble Ms. Justice {JUDGES[(pid + 1) % 4]} delivered the judgment for the Bench."),
        ("FAC", bank["FAC"][variant]),
        ("RLC", GENERIC_RLC[pid % 2]),
        ("ISSUE", bank["ISSUE"][variant]),
        ("ARG_PETITIONER", GENERIC_PETITIONER[pid % 2]),
        ("ARG_RESPONDENT", GENERIC_RESPONDENT[pid % 2]),
        ("ANALYSIS", bank["ANALYSIS"][variant]),
        ("STA", bank["STA"][variant % 2]),
        ("PRE_RELIED", bank["PRE_RELIED"][variant % 2]),
        ("RATIO", bank["RATIO"][variant]),
        ("RPC", GENERIC_RPC[pid % 2]),
        ("NONE", f"Page {pid % 9 + 1} of 14."),
    ]


def _make_doc(doc_id: str, pairs: list[Pair]) -> Document:
    sentences = [s for _, s in pairs]
    roles = [r for r, _ in pairs]
    return Document(doc_id=doc_id, text=" ".join(sentences), sentences=sentences,
                    roles=list(roles), gold_roles=list(roles))


def build_toy() -> Dataset:
    """Build the toy dataset in memory."""
    corpus: dict[str, Document] = {}
    queries: dict[str, Document] = {}
    qrels: dict[str, dict[str, int]] = {}
    for t_idx, topic in enumerate(TOPICS):
        for v in CORPUS_VARIANTS:
            did = f"{topic}_{v}"
            corpus[did] = _make_doc(did, _judgment(topic, t_idx * 4 + v, v))
        qid = f"q_{topic}"
        queries[qid] = _make_doc(qid, _judgment(topic, t_idx * 4 + QUERY_VARIANT, QUERY_VARIANT))
        qrels[qid] = {f"{topic}_{v}": grade for v, grade in zip(CORPUS_VARIANTS, QRELS_GRADES)}
    for v in range(5):
        # Same pid as query v, so the distractor repeats that query's preamble and procedural
        # boilerplate while its substantive roles come from a different topic.
        did = f"{DISTRACTOR_TOPIC}_{v}"
        corpus[did] = _make_doc(did, _judgment(DISTRACTOR_TOPIC, v * 4 + QUERY_VARIANT, v))
    all_q = sorted(queries)
    splits = {
        "all": all_q,
        "dev": [f"q_{t}" for t in TOPICS[:2]],
        "test": [f"q_{t}" for t in TOPICS[2:]],
    }
    return Dataset(name="toy", corpus=corpus, queries=queries, qrels=qrels, splits=splits)


def write_toy(directory: str | Path) -> Path:
    """Write the toy dataset as a trec-layout directory (corpus.jsonl, queries.jsonl, qrels.trec, splits.json)."""
    from rrlir.data.base import write_documents, write_qrels_trec

    ds = build_toy()
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    write_documents(root / "corpus.jsonl", [ds.corpus[d] for d in sorted(ds.corpus)])
    write_documents(root / "queries.jsonl", [ds.queries[q] for q in sorted(ds.queries)])
    write_qrels_trec(ds.qrels, root / "qrels.trec")
    write_json(root / "splits.json", ds.splits)
    return root
