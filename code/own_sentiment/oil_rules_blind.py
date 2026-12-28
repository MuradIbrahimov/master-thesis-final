"""Rule-based direction of a sentence about the oil market."""
import re

FUEL = (r"(?:(?:light|heavy|sweet|sour|medium|low|high|ultra|sulfur|imported|domestic|total|spot|retail|regular|"
        r"grade|motor|residential|average|residual|distillate|heating|jet|diesel|gasoline|crude|oil|oils|petroleum|"
        r"liquid|liquids|fuel|fuels|other|products?|hydrocarbon|ulsd|rbob|wti|brent|west texas intermediate)[ -]+)")
FUELS = rf"(?:{FUEL}|and |/)*"

# Something moving in this direction is UP / DOWN.
UP = (r"increas\w*|ris(?:e|es|en|ing)|rose|grow(?:s|n|ing)?|grew|growth|higher|highs?|highest|rais(?:e|es|ed|ing)|"
      r"climb\w*|jump\w*|surg(?:e|es|ed|ing)|soar\w*|spik\w*|gain(?:s|ed|ing)?|rebound\w*|recover(?:s|ed|ing|y)?|"
      r"strong|stronger|strongest|strength\w*|robust|boost\w*|expan(?:d|ds|ded|ding|sion)|accelerat\w*|escalat\w*|"
      r"record|upward|upturn|elevated|exceed\w*|larger|greater|additional|resum\w*|restart\w*|restor\w*|support\w*|"
      r"stimulat\w*|firm|firmer|rall(?:y|ied|ies)|bolster\w*|ramp\w*|widen\w*|double[sd]?|up|above|new|return|comeback|pick(?:s|ed|ing)? up")
DOWN = (r"decreas\w*|declin\w*|fall(?:s|en|ing)?|fell|drop(?:s|ped|ping)?|lower|lowers|lowered|lowering|lowest|low|lows|"
        r"reduc\w*|cut|cuts|cutting|cutbacks?|curtail\w*|slow|slows|slowed|slower|slowing|slowdown|weak|weaker|"
        r"weakest|weaken\w*|weakness|shrink\w*|shrank|contract(?:ed|ing|ion)|slump\w*|plung\w*|plummet\w*|"
        r"collaps\w*|tumbl\w*|slid|slide[sd]?|sliding|slip\w*|eas(?:e|es|ed|ing)|soften\w*|soft|softer|dip|dips|"
        r"dipped|sluggish|depress\w*|dampen\w*|constrain\w*|limited|limiting|limits?|restrain\w*|restrict\w*|"
        r"downward|downturn|diminish\w*|los[ts]|loss|losses|losing|shut\w*|smaller|smallest|less|tepid|curb\w*|"
        r"halt\w*|delay\w*|erosion|erod\w*|down|below|retreat\w*|moderat(?:es|ed|ing)|narrow\w*|disrupt(?:ed|ing)|interrupt\w*|underproduc\w*")

NOISE = [
    r"\([^()]*\)",                                           # remarks in brackets
    r"u\.?s\.? energy information administration \|? ?short.term energy outlook(?: \w+ (?:19|20)\d\d)?(?: \d+\b)?",
    r"lower[- ]+48", r"(?:lower|upper)(?: and (?:lower|upper))? (?:limits?|bounds?|end)\b", r"(?:high|low) end\b",
    r"(?:low|high|ultra-low|lower|higher)[- ]sulfur", r"growing season|record keeping|slide \d",
    r"(?:make|made|makes|making|set|end|ends|follow|catch) up\b", r"up to\b", r"\bnew (?:york|england|mexico|jersey|zealand)",
    r"\bin return\b", r"\b(?:over|from|than|with|to) (?:the )?(?:depressed|low|high|elevated|record|reduced|weak|strong)(?:er)? levels?", r"(?:as well as|as high as|as low as)\b", r"\bbreak ?down\b",
    r"\b(?:higher|lower|less|more|above|below|over|under) (?:than )?(?:the )?(?:\w+ ){0,3}(?:brent|wti)\b(?: \w+){0,3}",
    r"\bin addition\b|\bon average\b|\ban average(?: of)?\b", r"\bat an? \w+ rate\b(?= of)",
]
MONTH = (r"(?:january|february|march|april|may(?= \d)|june|july|august|september|october|november|december)")
UNIT = (r"(?:percent(?:age points?)?|%|million|billion|thousand|trillion|barrels?|bbls?|gallons?|gal|cents?|dollars?|"
        r"mmbbl|mb/d|b/d|bbl/d|/b\b|/bbl|/gal|/d\b|per|a day|day|b\b|bcf\w*|cubic feet|btu|mmbtu|mcf|tons?|"
        r"[-/ ]|‐|\([a-z/$]+\))")

# (tag, sign for the oil owner, signal when no movement word is attached, pattern). Order matters: specific first.
TOPICS = [
    # not about the value of oil: movements of these topics count as 0
    ("NONE", 0, 0, r"supply[ -/]*(?:and|/|-)[ -/]*demand|demand and supply|(?:crack |price )?spreads?\b|(?:refin\w+ |crack |"
                   r"profit |gasoline |wholesale |distillate )*margins?|(?:price )?(?:discounts?|differentials?|premiums?)|"
                   r"volatility|uncertainty|confidence interval|market share|taxes|imports?|pipeline capacity|"
                   r"refin(?:ery|ing) capacity|(?:natural gas|(?<!petroleum )gas|wellhead|henry hub|coal|electricity|power|propane|ethanol|biofuels?|"
                   r"biodiesel|renewable|hydro\w*|wind|solar|nuclear|hgl|lng|marketed|dry)(?:[- ]\w+){0,2} (?:prices?|costs?|"
                   r"production|generation|demand|consumption|inventor\w+|stocks?|storage|exports?|supply|supplies|expenditures)|"
                   r"(?:refinery|gasoline|distillate|diesel|heating oil|jet fuel) (?:production|output|yields?|exports?)|"
                   r"natural gas|emissions|(?:shipping|freight|tanker|transportation|charter\w*) (?:rates?|costs?)"),
    ("RELIEF", -1, 1, r"(?:lift|eas|remov|suspen|end|waiv|relax)\w* (?:of |the |all |most |some |its |u\.?n\.? |international |"
                      r"against |iran\w* |iraq\w* |nuclear|oil|-|related )*sanctions|sanctions (?:relief|waivers?|\w* ?\w* ?"
                      r"(?:lifted|removed|eased|suspended))"),
    ("UPPRESS", 1, 1, r"(?:upward|upside) (?:price |oil |crude )*(?:pressures?|risks?)|(?:upward|price) pressures? on"),
    ("DNPRESS", -1, 1, r"downward (?:price |oil |crude )*(?:pressures?|risks?)|downside (?:price )?risks?"),
    ("UPPRESS", 1, 0, r"pressures? on (?:\w+ ){0,4}prices"),
    ("COMPLIANCE", 1, 0, r"compliance|adherence"),
    ("CAPACITY", -1, 0, r"(?:surplus|spare|excess|idle)(?: \w+){0,4} capacity"),
    ("GLUT", -1, 1, r"glut|contango|over-?suppl\w+|surplus(?:es)?|excess (?:oil |crude )*(?:suppl\w+|inventor\w+|stocks?)|ample|abundan\w+|"
                    r"over-?produc\w+|well[- ]supplied|(?:supply|production) (?:growth )?(?:exceed\w*|outpac\w*)(?: \w+){0,4} (?:demand|consumption)|loosen\w*"),
    ("TIGHT", 1, 1, r"tight(?:er|en\w*|ness)?(?= (?:\w+ ){0,3}(?:market|suppl|balance|inventor|stock|condition))|tightness|tightening|"
                    r"backwardation|(?:market|supplies|stocks|inventories|balances?)(?: \w+){0,4} tight\w*|shortages?|shortfalls?|supply deficits?|"
                    r"(?:demand|consumption) (?:growth )?(?:exceed\w*|outpac\w*|outstrip\w*)(?: \w+){0,4} (?:supply|production)(?: growth)?"),
    ("CUT", 1, 1, r"(?:production|output|supply|quota|opec|planned|voluntary|announced|agreed|target)[- ](?:\w+ )?(?:cut(?:s|back|backs)?|"
                  r"reductions?|restraints?|curtailments?|adjustments)\b|cuts (?:in|to|of) (?:\w+ ){0,3}(?:production|output|supply|quotas?)"),
    ("DISRUPT", 1, 1, r"(?:\w+ )?(?:supply |production |export |oil |crude |unplanned |pipeline )*(?:disruptions?|outages?|interruptions?)|"
                      r"unrest|tensions?|hurricanes?|strikes?\b|sabotage|\bwar\b|hostilities|conflicts?|sanctions|embargo|attacks?|"
                      r"supply (?:loss(?:es)?|concerns?|problems?)|production losses"),
    ("SLUMP", -1, 1, r"recessions?|(?:economic|financial|global|asian) (?:\w+ )?(?:slowdown|downturn|crisis|weakness|contraction|problems)|"
                     r"slowdown in (?:\w+ ){0,3}econom\w+|demand (?:destruction|weakness|concerns)"),
    ("STOCKDRAW", 1, 1, r"(?:inventory|stock|storage|inventories) (?:draws?|withdrawals?|draw-?downs?|declines?)|"
                        r"(?:draws?|withdrawals?|draw-?downs?|drawn)(?: \w+){0,5} (?:inventor\w+|stocks|storage)|(?:stocks|inventories) "
                        r"(?:\w+ ){0,3}drawn|draws?\b"),
    ("STOCKBUILD", -1, 1, r"(?:inventory|stock|stocks|storage)[- ](?:\w+ )?(?:builds?|buildups?|build-ups?|building|increases?|growth)|"
                          r"builds?(?: ?-?up)?(?: \w+){0,4} (?:inventor\w+|stocks)|(?:stocks|inventories) (?:\w+ ){0,3}(?:built|build|builds)|"
                          r"builds?\b"),
    ("NEWSUPPLY", -1, 1, r"(?:com|br|cam)\w+(?: \w+){0,4} on(?:-?line| line| ?-?stream)|(?:start(?:ed|s|ing)?|beg[iau]n\w*|new) "
                         r"(?:oil |crude )*production|new (?:\w+ )?(?:fields?|projects?|discoveries)|start-?ups? of"),
    ("STOCKS", -1, 0, r"inventor(?:y|ies)|stocks?\b(?! market)|stockpiles?|storage|days'? (?:of )?(?:supply|cover)|(?:days.)?forward.cover"),
    ("DOLLAR", -1, 0, r"(?:u\.?s\.? |the )(?:dollar|usd)\b(?!-| ?denom)"),
    ("ECONOMY", 1, 0, r"econom(?:y|ies)|economic (?:activity|growth|output|conditions|recovery|expansion)|gdp|gross domestic product|"
                      r"manufacturing(?: activity)?|industrial (?:production|output|activity)|equity (?:prices|markets?)|stock markets?"),
    ("DEMAND", 1, 0, r"call on opec|demand for opec(?: \w+)?|demands?|consumption|refinery (?:\w+ )?(?:runs|inputs|utilization)|"
                     r"vehicle miles|(?:highway |air )?travel|petroleum use|(?:gasoline|fuel) use|product supplied"),
    ("COLD", 1, 1, r"cold(?:er|est)?(?=[- ])"),
    ("WARM", -1, 1, r"warm(?:er|est)?(?=[- ])|mild(?:er)?(?=[- ])"),
    ("PRICE", 1, 0, r"(?:acquisition )?costs? of (?:\w+ ){0,2}(?:crude|oil)|refiner acquisition cost|prices?|expenditures|futures|"
                    r"\b(?:wti|brent)\b(?! (?:crude|oil|spot|front|price|and|futures|/))"),
    ("SUPPLY", -1, 0, r"supply|supplies|production|output|exports?|quotas?|rigs?(?: counts?)?|drilling(?: activity)?|"
                      r"capacity|barrels produced"),
]
SIGN = {name: sign for name, sign, _, _ in TOPICS}
DEFAULT = {name: default for name, _, default, _ in TOPICS}
TOPIC_RE = [(name, re.compile(rf"\b(?:{pattern})(?![a-z])")) for name, _, _, pattern in TOPICS]
NOISE_RE = re.compile("|".join(NOISE))
UP_RE, DOWN_RE = (re.compile(rf"(?<![\w-])(?:{words})(?!\w|-(?!than))") for words in (UP, DOWN))
NUMBER_RE = re.compile(rf"(?:\b(?:by|of|about|around|nearly|almost|approximately|over|only|roughly|some|a further|more than|"
                       rf"less than|an estimated) )*\$?\d+(?:[,.]\d+)*(?:th|st|nd|rd|s)?(?:{UNIT})*")
OIL_RE = re.compile(r"\boils?\b|crude|petroleum|gasoline|diesel|distillate|liquid|opec|wti|brent|barrel|bbl|b/d|fuel")
GAS_RE = re.compile(r"natural gas|\bgas\b|electric|coal|henry hub|bcf|mcf|wellhead|cubic feet|mmbtu|megawatt|propane|ethanol|carbon|co2")
CORE_OIL_RE = re.compile(r"crude|petroleum|gasoline|diesel|distillate|opec|wti|brent|heating oil|liquid|oil (?:price|prod|demand)|barrel|bbl|b/d")

# Clause borders; the subject is carried over a border when a clause has none of its own.
BORDER_RE = re.compile(r"[;:,()]|\b(?:while|whereas|but|as|because|since|which|when|after|before|with|due to|owing to|if|"
                       r"(?<!-)than|resulting|leading|reflecting|causing|compared|followed|driven|although|though|and then|so)\b")
# Background that is overruled by the main statement: "despite ...," / "partially offset by ..." / "due to high prices".
CONCESSION_RE = re.compile(r"\b(?:despite|although|even though|though|even if|in spite of|notwithstanding|even as|rather than|instead of)\b[^,;]*[,;]?|"
                           r"^ ?(?:after|following)\b[^,]*,|(?:due to|because of|response to|influenced[ \w]* by) [^,;]*\bprices?\b[^,;]*|"
                           r"\b(?:partially|partly|somewhat|only|slightly)?[- ]*offset(?:ting|s)?\b.*")
NEGATION_RE = re.compile(r"\b(?:not(?! only)|no|never|without|fail(?:s|ed)?|prevent(?:s|ed|ing)?|unlikely|neither|nor|avoid)\b")
PREPOSITION = {"of", "in", "by", "from", "for", "to", "with"}
STOP = set("in of for to from by on at is are was were be been has have had will would could should may might can "
           "and or that this it than".split())


def clean(text):
    """Lower-case text without numbers, dates and misleading phrases."""
    text = text.lower().replace("‐", "-").replace("’", "'").replace("–", "-")
    text = re.sub(r"\boil and (?:natural )?gas\b", "oil", text)
    # "0.2 million b/d more than" is a comparison, "more than 0.2 million" is not
    text = re.sub(rf"(\d(?:{UNIT})*)more\b", r"\1 higher", text)
    text = re.sub(rf"(\d(?:{UNIT})*)less\b", r"\1 lower", text)
    # "above / below" only counts against a benchmark, not against a number
    text = re.sub(r"\b(?:above|below) (?=\$?\d)(?!\d+-year)", " ", text)
    text = NOISE_RE.sub(" ", text)
    text = re.sub(rf"\b(?:in |during |by |on |since |of |for |from )*(?:early |late |mid-?|the )*{MONTH}(?: \d+)?\b", " ", text)
    text = NUMBER_RE.sub(" ", text)
    text = re.sub(r"\s+", " ", text)
    return re.sub(r"\b(?:levels?|amounts?|volumes?|rates?|pace) of (?=[a-z])", "", text)     # "high level of stocks"


def tag(text):
    """Replace topics by upper-case tags and movement words by UP / DOWN."""
    for name, pattern in TOPIC_RE:
        text = pattern.sub(f" {name} ", text)
    text = DOWN_RE.sub(" DOWN ", UP_RE.sub(" UP ", text))
    text = re.sub(rf"\b{FUELS}(?=[A-Z])", " ", text)          # "UP crude oil PRICE" -> "UP PRICE"
    return re.sub(r"DOWN\s+(?:[a-z]+\s+)?UP\b", "DOWN", text)  # "slower growth" is a slowdown


def find_topic(words, i, carried):
    """(position, topic) of the topic that the movement word at position i describes."""
    steps, j = 0, i + 1
    if j < len(words) and words[j] in {"in", "of", "for", "to", "on"}:   # "increase in demand"
        j += 1
    while j < len(words) and steps < 4 and words[j] not in STOP and words[j] not in {"UP", "DOWN"}:
        if words[j] in SIGN:
            return j, words[j]
        j, steps = j + 1, steps + 1
    before = [k for k in range(i) if words[k] in SIGN and words[k] not in ("COLD", "WARM")]
    heads = [k for k in before if k == 0 or not PREPOSITION & set(words[max(0, k - 2):k])]
    if before:
        k = (heads or before)[-1]
        return k, words[k]
    return None, carried


def signals(text):
    """List of (topic, +1 / -1) for one cleaned and tagged text."""
    found, carried = [], None
    for clause in BORDER_RE.split(text):
        words = re.findall(r"[A-Za-z][\w'-]*", clause)
        linked = {}
        for i, word in enumerate(words):
            if word not in ("UP", "DOWN"):
                continue
            position, topic = find_topic(words, i, carried)
            if topic is None:
                continue
            move = 1 if word == "UP" else -1
            if NEGATION_RE.search(" ".join(words[max(0, i - 6):i + 1])):
                move = -move
            linked.setdefault((position, topic), []).append(move)
        for (_, topic), moves in linked.items():
            # "slower growth in demand": a DOWN next to an UP on the same topic describes a slowdown
            move = -1 if -1 in moves else max(moves)
            found.append((topic, SIGN[topic] * move))
        for position, word in enumerate(words):
            if word in SIGN:
                if not PREPOSITION & set(words[max(0, position - 2):position]):
                    carried = word                            # subject for a following clause
                if DEFAULT[word] and "averaged" not in words and (position, word) not in linked and not NEGATION_RE.search(" ".join(words[max(0, position - 4):position])):
                    found.append((word, SIGN[word] * DEFAULT[word]))
    return [(topic, value) for topic, value in found if value]


def trajectory(sentence, text):
    """Direction of plain number rows: "$43 in 2009 and $55 in 2010", "$27 this year compared with $28 last year"."""
    topic = next((w for w in re.findall(r"[A-Z]{3,}", text) if w in SIGN), None)
    if topic not in ("PRICE", "DEMAND", "SUPPLY", "STOCKS") or "NONE" in text or "respectively" in sentence:
        return 0
    first, last = None, None
    versus = re.search(r"\$(\d[\d.]*)[^$]{0,60}(?:compared (?:with|to)|versus|from)[^$]{0,40}\$(\d[\d.]*)", sentence)
    rows = re.findall(r"(\$?)(\d+(?:\.\d+)?)(?! ?percent|%|-)[^\d$]{3,45}\b((?:19|20)\d\d)\b", sentence)
    if len(rows) >= 2 and rows[0][0] == rows[-1][0] and rows[0][2] < rows[-1][2]:
        first, last = float(rows[0][1]), float(rows[-1][1])
    elif versus:
        last, first = (float(number.rstrip(".")) for number in versus.groups())
    if not first or not last or abs(last / first - 1) < 0.02 or not 0.3 < last / first < 3:
        return 0
    return SIGN[topic] * (1 if last > first else -1)


def weigh(values):
    """+1 / -1 if one side clearly dominates, else 0."""
    plus, minus = values.count(1), values.count(-1)
    if plus > 2 * minus or (plus and not minus):
        return 1
    if minus > 2 * plus:
        return -1
    return 0


def direction(sentence: str) -> int:
    """+1 positive, -1 negative, 0 neutral or mixed for the value of oil."""
    low = sentence.lower()
    if not OIL_RE.search(low) and GAS_RE.search(low) or GAS_RE.search(low) and not CORE_OIL_RE.search(low):
        return 0                                              # other energy markets
    text = clean(sentence)
    main = signals(tag(CONCESSION_RE.sub(" , ", text))) or signals(tag(text))
    if not main:
        return trajectory(sentence, tag(text))
    price = [value for topic, value in main if topic in ("PRICE", "UPPRESS", "DNPRESS")]
    return weigh(price) if price else weigh([value for _, value in main])
