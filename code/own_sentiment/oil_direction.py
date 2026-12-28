"""Score oil sentences by what they mean for the owner of oil."""

import re

import numpy as np
import pandas as pd

from reports import DATA

TOPICS = {
    "price": (1, r"prices?|priced"),
    "demand": (1, r"demand|consumption|use"),
    "supply": (-1, r"supply|supplies|production|output|capacity|quotas?|targets?"),
    "inventory": (-1, r"inventory|inventories|stocks?|stockpiles?|storage"),
    "disruption": (1, r"disruptions?|outages?|sanctions|embargo|hurricanes?"),
}
IMPLIED = {"benchmark": "price", "opec": "supply"}
UP = (
    r"ris(?:e|es|en|ing)|rose|increas(?:e|es|ed|ing)|gr(?:ow|ows|ew|own|owing|owth)"
    r"|up|upward|upwards|higher|highest|high|gain(?:s|ed|ing)?|climb(?:s|ed|ing)?"
    r"|recover(?:s|ed|ing|y)?|rebound(?:s|ed|ing)?|expand(?:s|ed|ing)?|expansions?"
    r"|exceed(?:s|ed|ing)?|above|strong|stronger|strengthen(?:s|ed|ing)?|surg(?:e|es|ed|ing)"
    r"|boost(?:s|ed|ing)?|builds?|more|greater|larger|additional|jump(?:s|ed)?|elevated"
    r"|upper|rais(?:e|es|ed|ing)|accelerat(?:e|es|ed|ing)|peak(?:s|ed|ing)?|ample|firm|support(?:s|ed|ing)?"
)
DOWN = (
    r"fall(?:s|en|ing)?|fell|declin(?:e|es|ed|ing)|decreas(?:e|es|ed|ing)|drop(?:s|ped|ping)?"
    r"|down|downward|downwards|lower|lowest|low|lowered|lowering|reduc(?:e|es|ed|ing|tions?)"
    r"|cuts?|cutting|cutbacks?|less|below|weak|weaker|weaken(?:s|ed|ing)?|slow(?:s|er|ed|ing)?"
    r"|shrink(?:s|ing)?|shrank|draws?|drawdowns?|withdrawals?|shut|curtail(?:s|ed|ing|ments?)?"
    r"|limit(?:s|ed|ing)?|smaller|fewer|loss|losses|lost|tight|tighter|tightening|eas(?:e|es|ed|ing)"
    r"|slid(?:e|es|ing)?|plunged?|collapsed?|eroding|subdued|sink(?:s|ing)?|sank"
)
MODIFIERS = set(
    "more greater larger additional strong stronger high higher "
    "less smaller slower slow weak weaker low lower fewer".split()
)
# Fixed phrases with a clear meaning. They replace the words they contain.
PHRASES = (
    (1, r"tight(?:er|ening|ness)?(?: \w+)? (?:oil )?(?:market|balance)s?|supply shortages?"),
    (-1, r"oversupply|over-supply|glut|excess supply|oversupplied"
        r"|surplus(?! (?:crude|oil|production|capacity))|weigh(?:s|ed|ing)? on"),
)
OTHER_FUEL = r"(?:natural gas|coal|electricity|ethanol|propane|biofuels?|renewables?|power|nuclear)"
# Price gaps and probabilities say nothing about the direction of the oil price.
SKIP = re.compile(
    r"crack spread|refin(?:ing|er) margin|confidence interval|implied volatility"
    r"|(?:less|lower|more|higher) than (?:the )?(?:Brent|WTI)|discount|premium",
    re.I,
)
NAMES = re.compile(r"lower[-‐ ]48|tight[-‐ ]oil", re.I)
CLAUSE = re.compile(
    r"[;:()—–]|,(?!\d)|\b(?:while|although|though|but|whereas|because|as|since|after|which|and|when|if|despite)\b",
    re.I,
)
NOT = re.compile(r"\b(?:not|no|without|never|little|prevent\w*|offset\w*)\b", re.I)
TOKEN = re.compile(
    "|".join(
        [rf"(?P<p{i}>\b(?:{words})\b)" for i, (_, words) in enumerate(PHRASES)]
        + [rf"(?P<other>\b{OTHER_FUEL}(?: \w+)? (?:prices?|demand|consumption|supply|production|use|inventor\w+)\b)"]
        + [rf"(?P<{name}>\b(?:{words})\b)" for name, (_, words) in TOPICS.items()]
        + [rf"(?P<up>\b(?:{UP})\b)", rf"(?P<down>\b(?:{DOWN})\b)"]
        + [r"(?P<benchmark>\b(?:Brent|WTI)\b)|(?P<opec>\bOPEC\b)"]
    ),
    re.I,
)


def clause_score(clause, inherited):
    """Return the summed direction of one clause and the topic it ends with."""
    total, topics, moves = 0, [], []
    for match in TOKEN.finditer(clause):
        kind, place = match.lastgroup, len(clause[: match.start()].split())
        if kind.startswith("p") and kind[1:].isdigit():
            total += PHRASES[int(kind[1:])][0]
        elif kind in TOPICS or kind in ("other", *IMPLIED):
            topics.append((place, kind))
        else:
            before = clause[: match.start()].split()[-3:]
            sign = 1 if kind == "up" else -1
            moves.append((place, -sign if NOT.search(" ".join(before)) else sign, match[0].lower()))
    # Brent and WTI stand for a price, and OPEC for supply, only when the clause
    # names no other topic.
    if any(kind not in IMPLIED for _, kind in topics):
        topics = [t for t in topics if t[1] not in IMPLIED]
    topics = [(place, IMPLIED.get(kind, kind)) for place, kind in topics]
    # "Supply disruptions" and "production outages" are about the disruption.
    if any(kind == "disruption" for _, kind in topics):
        topics = [t for t in topics if t[1] != "supply"]
    # Neighboring words act together: a larger decline is a fall, a smaller one a rise.
    joined = []
    for place, sign, word in moves:
        if joined and place - joined[-1][0] == 1:
            before = joined[-1]
            both = sign * before[1] if before[2] in MODIFIERS else before[1]
            joined[-1] = (place, both, word)
        else:
            joined.append((place, sign, word))
    moves = joined
    # Slower demand growth is a fall, not a rise and a fall.
    words = {word for *_, word in moves}
    if "growth" in words and len(moves) > 1:
        moves = [m for m in moves if m[2] != "growth"]
    if not topics and inherited:
        topics = [(0, inherited)]
    for place, sign, _ in moves:
        if topics:
            kind = min(topics, key=lambda t: abs(t[0] - place))[1]
            effect = 0 if kind == "other" else TOPICS[kind][0]
            total += sign * effect
    if not moves:
        total += sum(kind == "disruption" for _, kind in topics)
    return total, topics[-1][1] if topics else inherited


def direction(sentence):
    """+1 is good for the owner of oil, -1 is bad and 0 is neutral or mixed."""
    if SKIP.search(sentence):
        return 0
    total, topic = 0, None
    for clause in CLAUSE.split(NAMES.sub("", sentence)):
        score, topic = clause_score(clause, topic)
        total += score
    return int(np.sign(total))


def main():
    text = pd.read_csv(DATA / "sentences.csv")
    text["direction"] = [direction(s) for s in text.sentence]
    text[["report", "number", "direction"]].to_csv(
        DATA / "sentence_directions.csv", index=False, lineterminator="\n"
    )
    monthly = text.groupby(["report", "release"], as_index=False).agg(
        sentences=("direction", "size"), oil_direction=("direction", "mean")
    )
    monthly["oil_direction"] = monthly.oil_direction.where(monthly.sentences >= 5)
    monthly.to_csv(
        DATA / "monthly_directions.csv", index=False, float_format="%.8f", lineterminator="\n"
    )


if __name__ == "__main__":
    main()
