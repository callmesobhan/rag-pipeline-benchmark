"""Layer C — Deterministic Entity-Bound Numeric, Unit, Range, & Gold-Fact Verifier (B2 & B3).

Heuristic disclosure:
- Entity binding uses a configurable domain lexicon (`_ENTITY_CANONICAL_GROUPS` or `entity_lexicon` /
  `configs/entity_lexicon.yaml`) scoped to the enclosing clause.
- Unknown entities (missing from the lexicon) are NEVER marked supported; they are classified as
  `unverified` (`numeric_unverified_count`).
- `numeric_fidelity_rate = supported / (supported + contradicted)`.
- `evaluate_gold_facts` enforces positive entity matching, comparator compatibility (`=`, `<`/`<=`,
  `>`/`>=`), and excludes answer numbers unrelated to any gold fact from precision.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any

from rageval.schemas import GoldFact, RetrievedChunk

# Unit -> (dimension, canonical_unit, multiplier_to_canonical)
UNIT_CONVERSIONS: dict[str, tuple[str, str, float]] = {
    # Absorbed dose & biologically weighted dose (separate dimensions)
    "gy(rbe)": ("dose_rbe", "Gy(RBE)", 1.0),
    "gy": ("dose", "Gy", 1.0),
    "cgy": ("dose", "Gy", 0.01),
    "mgy": ("dose", "Gy", 0.001),
    "gy/fx": ("dose_per_fx", "Gy/fx", 1.0),
    "gy/fraction": ("dose_per_fx", "Gy/fx", 1.0),
    "gy per fraction": ("dose_per_fx", "Gy/fx", 1.0),
    "gy per fx": ("dose_per_fx", "Gy/fx", 1.0),
    "cgy/fx": ("dose_per_fx", "Gy/fx", 0.01),
    "cgy/fraction": ("dose_per_fx", "Gy/fx", 0.01),
    "cgy per fraction": ("dose_per_fx", "Gy/fx", 0.01),
    "cgy per fx": ("dose_per_fx", "Gy/fx", 0.01),
    "mgy/fx": ("dose_per_fx", "Gy/fx", 0.001),
    "mgy/fraction": ("dose_per_fx", "Gy/fx", 0.001),
    "mgy per fraction": ("dose_per_fx", "Gy/fx", 0.001),
    "mgy per fx": ("dose_per_fx", "Gy/fx", 0.001),
    # Radioactivity
    "gbq": ("activity", "GBq", 1.0),
    "mbq": ("activity", "GBq", 0.001),
    "kbq": ("activity", "GBq", 1e-6),
    "bq": ("activity", "GBq", 1e-9),
    "mci": ("activity", "GBq", 0.037),
    # Mass
    "kg": ("mass", "g", 1000.0),
    "mg": ("mass", "g", 0.001),
    "mcg": ("mass", "g", 1e-6),
    "ug": ("mass", "g", 1e-6),
    "μg": ("mass", "g", 1e-6),
    "grams": ("mass", "g", 1.0),
    "gram": ("mass", "g", 1.0),
    # Flow / Renal clearance
    "ml/min/1.73m2": ("flow", "mL/min", 1.0),
    "ml/min": ("flow", "mL/min", 1.0),
    # Pressure
    "mmhg": ("pressure", "mmHg", 1.0),
    # Volume
    "cc": ("volume", "mL", 1.0),
    "ml": ("volume", "mL", 1.0),
    "liters": ("volume", "mL", 1000.0),
    "liter": ("volume", "mL", 1000.0),
    # Length
    "cm": ("length", "mm", 10.0),
    "mm": ("length", "mm", 1.0),
    "meters": ("length", "mm", 1000.0),
    "meter": ("length", "mm", 1000.0),
    # Time
    "years": ("time", "h", 8760.0),
    "year": ("time", "h", 8760.0),
    "yrs": ("time", "h", 8760.0),
    "yr": ("time", "h", 8760.0),
    "months": ("time", "h", 730.0),
    "month": ("time", "h", 730.0),
    "weeks": ("time", "h", 168.0),
    "week": ("time", "h", 168.0),
    "wks": ("time", "h", 168.0),
    "days": ("time", "h", 24.0),
    "day": ("time", "h", 24.0),
    "hours": ("time", "h", 1.0),
    "hour": ("time", "h", 1.0),
    "hrs": ("time", "h", 1.0),
    "hr": ("time", "h", 1.0),
    "minutes": ("time", "h", 1.0 / 60.0),
    "min": ("time", "h", 1.0 / 60.0),
    # Ratio / Percentage
    "%": ("ratio", "ratio", 0.01),
    # Energy
    "mev": ("energy", "MeV", 1.0),
    "kev": ("energy", "MeV", 0.001),
    # Counts
    "patients": ("count", "patients", 1.0),
    "patient": ("count", "patients", 1.0),
    "fractions": ("fractions", "fractions", 1.0),
    "fraction": ("fractions", "fractions", 1.0),
    "cycles": ("cycles", "cycles", 1.0),
    "cycle": ("cycles", "cycles", 1.0),
}

_SORTED_UNITS = sorted(UNIT_CONVERSIONS.keys(), key=len, reverse=True)
_UNIT_ALT = "|".join(re.escape(u).replace(r"\ ", r"\s+") for u in _SORTED_UNITS)

RANGE_QUANTITY_RE = re.compile(
    rf"(?<![A-Za-z0-9_])"
    rf"(?P<low>\d+(?:,\d{{3}})*(?:\.\d+)?)"
    rf"\s*(?:-|–|—|to)\s*"
    rf"(?P<high>\d+(?:,\d{{3}})*(?:\.\d+)?)"
    rf"\s*"
    rf"(?P<unit>{_UNIT_ALT})"
    rf"(?![A-Za-z0-9_/])",
    re.IGNORECASE,
)

QUANTITY_RE = re.compile(
    rf"(?<![A-Za-z0-9_])"
    rf"(?P<comp><=|>=|<|>|≤|≥)?\s*"
    rf"(?P<value>\d+(?:,\d{{3}})*(?:\.\d+)?)"
    rf"\s*"
    rf"(?P<unit>{_UNIT_ALT})"
    rf"(?![A-Za-z0-9_/])",
    re.IGNORECASE,
)

CLINICAL_STAT_RE = re.compile(
    r"\b(?P<label>p(?:-value)?|HR|OR|RR|IRR|SMD|MD|n)\s*(?P<comp>=|<=|>=|<|>|≤|≥|:)?\s*"
    r"(?P<value>\d+(?:\.\d+)?)\b",
    re.IGNORECASE,
)

RATIO_DECIMAL_RE = re.compile(
    r"\b(?:ratio|fraction|threshold|probability|alpha/beta|α/β)\s*(?:=|of|is)?\s*(?P<value>0\.\d+)\b",
    re.IGNORECASE,
)

# Prose comparator prefix immediately preceding a numeric match
_PROSE_LT_RE = re.compile(r"\b(?:below|under|less\s+than|fewer\s+than)\s*$", re.IGNORECASE)
_PROSE_LE_RE = re.compile(r"\b(?:at\s+most|no\s+more\s+than|up\s+to|maximum\s+of)\s*$", re.IGNORECASE)
_PROSE_GT_RE = re.compile(r"\b(?:above|over|greater\s+than|more\s+than|exceeding)\s*$", re.IGNORECASE)
_PROSE_GE_RE = re.compile(r"\b(?:at\s+least|minimum\s+of)\s*$", re.IGNORECASE)

# Clause splitters within a sentence (B2.2)
_CLAUSE_BOUNDARY_RE = re.compile(
    r"[.;,\n]+|\b(?:while|whereas)\b|\band\s+(?=(?:the\s+)?[a-z]{3,})",
    re.IGNORECASE,
)

_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "can", "may", "should", "must", "than",
    "per", "total", "mean", "max", "min", "dose", "limit", "value", "about",
    "approximately", "around", "equal", "less", "more", "over", "under",
    "constraint", "conventional", "fractionation", "standard", "delivered",
    "resulting", "yields", "below", "above", "remains", "remain", "keep",
    "keeping", "risk", "using", "used", "reported", "colleague", "claim",
    "claims", "actual", "true", "incorrect", "false", "guideline", "guidelines",
}

# B2.1: Heuristic organ/entity lexicon (interventions like spacer/hydrogel are NOT organs)
_ENTITY_CANONICAL_GROUPS: dict[str, set[str]] = {
    "spinal_cord": {"spinal", "cord", "myelopathy", "cns"},
    "kidney": {"kidney", "kidneys", "renal", "nephropathy", "nephrotoxicity", "mkd", "egfr"},
    "rectum": {"rectal", "rectum", "bowel"},
    "bladder": {"bladder", "vesical"},
    "urethra": {"urethra", "urethral"},
    "penile_bulb": {"penile", "bulb"},
    "femoral_head": {"femoral", "femur"},
    "prostate": {"prostate", "prostatic"},
    "seminal_vesicles": {"seminal", "vesicle", "vesicles"},
    "liver": {"liver", "hepatic"},
    "lung": {"lung", "pulmonary", "nsclc", "pneumonitis"},
    "brainstem": {"brainstem", "chiasm", "optic"},
    "lu177": {"lutetium", "177lu", "lu-177", "psma", "psma-617"},
    "fractionation": {"fractionation", "fraction", "fractions", "fx", "bed", "bed10", "sbrt"},
}

_COMPATIBLE_DOSE_DIMS = {"dose", "dose_per_fx"}

_REFUTATION_RE = re.compile(
    r"\b(?:incorrect|false|wrong|inaccurate|untrue|erroneous|misleading|"
    r"refute[ds]?|contradict[s]?|not\s+(?:the\s+)?(?:limit|constraint|correct|true|supported)|"
    r"instead\s+of|rather\s+than|does\s+not\s+support|discrepancy)\b",
    re.IGNORECASE,
)


def load_entity_lexicon(path: Path | str) -> dict[str, set[str]]:
    """Load an optional heuristic entity lexicon YAML file (`entities: {group: [terms...]}`)."""
    import yaml

    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    raw = data.get("entities", data)
    return {str(k).lower(): {str(t).lower() for t in v} for k, v in raw.items() if isinstance(v, list)}


def load_unit_lexicon(path: Path | str) -> dict[str, Any]:
    """Load an optional extensible unit lexicon YAML file (`units` + `magnitudes` + `compact_magnitudes`)."""
    import yaml

    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    units_raw = data.get("units") or {}
    units: dict[str, dict[str, Any]] = {}
    for canonical_key, spec in units_raw.items():
        if not isinstance(spec, dict):
            continue
        aliases = [str(a) for a in (spec.get("aliases") or [])]
        entry: dict[str, Any] = {
            "aliases": aliases,
            "dimension": str(spec.get("dimension") or f"unit_{str(canonical_key).lower()}"),
        }
        if "prefix_aliases" in spec and spec.get("prefix_aliases") is not None:
            entry["prefix_aliases"] = [str(a) for a in spec["prefix_aliases"]]
        else:
            entry["prefix_ok"] = bool(spec.get("prefix_ok", False))
        units[str(canonical_key)] = entry
    magnitudes = {
        str(k).lower(): float(v)
        for k, v in (data.get("magnitudes") or {}).items()
    }
    compact_magnitudes = {
        str(k): float(v)
        for k, v in (data.get("compact_magnitudes") or {}).items()
    }
    out: dict[str, Any] = {"units": units, "magnitudes": magnitudes}
    if compact_magnitudes:
        out["compact_magnitudes"] = compact_magnitudes
    return out


@dataclass
class NumericQuantity:
    """Extracted numeric quantity normalized to canonical SI/clinical units."""

    value: float
    unit: str
    canonical_value: float
    canonical_unit: str
    dimension: str
    entity_context: str
    raw_text: str
    comparator: str = "="
    range_high: float | None = None
    canonical_range_high: float | None = None
    ambiguous_entity: bool = False
    anaphoric_unresolved: bool = False
    bound_entities: frozenset[str] = frozenset()
    attribute_tokens: frozenset[str] = frozenset()
    study_group: str | None = None  # K1: "intervention" / "control" when stated unambiguously
    # L1: wording around the number, used only to decide support in `audit_numeric_fidelity`
    statement_words: frozenset[str] = field(default=frozenset(), repr=False)
    words_before: frozenset[str] = field(default=frozenset(), repr=False)
    words_after: frozenset[str] = field(default=frozenset(), repr=False)
    negated: bool = field(default=False, repr=False)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["bound_entities"] = sorted(self.bound_entities)
        d["attribute_tokens"] = sorted(self.attribute_tokens)
        for key in ("statement_words", "words_before", "words_after", "negated"):
            del d[key]
        return d


@dataclass
class NumericAuditResult:
    """Result of deterministic entity-bound numeric, unit, and gold-fact verification."""

    numeric_fidelity_rate: float | None
    hard_numeric_contradiction_count: int
    total_answer_quantities: int
    supported_quantities: int
    numeric_unverified_count: int = 0
    contradictions: list[dict[str, Any]] = field(default_factory=list)
    unsupported: list[dict[str, Any]] = field(default_factory=list)
    gold_fact_recall: float | None = None
    gold_fact_precision: float | None = None
    critical_numeric_error_rate: float | None = None
    gold_fact_unrelated_answer_numbers: int = 0
    gold_fact_uncovered_count: int = 0
    gold_fact_unparsed_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_quantity(
    value: float,
    unit: str,
    *,
    unit_lexicon: dict[str, Any] | None = None,
) -> tuple[float, str, str]:
    """Normalize `(value, unit)` into `(canonical_value, canonical_unit, dimension)`."""
    key = re.sub(r"\s+", " ", unit.strip().lower())
    if key == "g":
        return (value, "g", "mass")
    if key == "h":
        return (value, "h", "time")
    if key == "d":
        return (value * 24.0, "h", "time")
    if key == "l":
        return (value * 1000.0, "mL", "volume")
    if key == "m":
        return (value * 1000.0, "mm", "length")
    if key == "k":
        return (value, "K", "temperature")
    if key in UNIT_CONVERSIONS:
        dimension, canonical_unit, factor = UNIT_CONVERSIONS[key]
        return (value * factor, canonical_unit, dimension)
    if unit_lexicon:
        units_cfg = unit_lexicon.get("units") or {}
        mag_cfg = {str(k).lower(): float(v) for k, v in (unit_lexicon.get("magnitudes") or {}).items()}
        mult = 1.0
        rem = key
        parts = rem.split(" ", 1)
        if len(parts) == 2 and parts[0] in mag_cfg:
            mult = mag_cfg[parts[0]]
            rem = parts[1].strip()
        for canonical_unit, spec in units_cfg.items():
            if not isinstance(spec, dict):
                continue
            aliases = {str(a).lower() for a in (spec.get("aliases") or [])}
            aliases.update(str(a).lower() for a in (spec.get("prefix_aliases") or []))
            aliases.add(str(canonical_unit).lower())
            if rem in aliases:
                dim = str(spec.get("dimension") or f"unit_{str(canonical_unit).lower()}")
                return (value * mult, str(canonical_unit), dim)
    return (value, unit.strip(), "unknown")


_ANAPHORIC_OR_ATTRIBUTE_TOKENS: set[str] = {
    # Pronouns & determiners
    "it", "this", "that", "which", "these", "those", "both",
    # Attribute & measurement words
    "value", "limit", "constraint", "dose", "rate", "mean", "median",
    "maximum", "minimum", "dmax", "dmean", "d90", "d2cc",
    "v70", "v75", "v60", "v50", "v40",
    # Time & state words
    "baseline", "after", "before", "follow-up", "months", "years", "weeks",
    "actual", "reported", "observed",
}

_DOSE_VOL_ATTR_RE = re.compile(r"^[vd]\d+(?:cc)?$", re.IGNORECASE)

_SUBJECT_STOP_VERB_RE = re.compile(
    r"\b(?:was|were|is|are|reached|fell|rose|decreased|increased|remained|measured)\b",
    re.IGNORECASE,
)

_FUNCTION_WORDS: set[str] = {
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "with", "from",
    "by", "as", "and", "or", "but", "than", "per",
}


def _subject_span_is_anaphoric(clause_prefix: str) -> bool:
    """C1: True iff the subject span (clause start to first verb or number) has no own subject noun."""
    verb_match = _SUBJECT_STOP_VERB_RE.search(clause_prefix)
    subj_text = clause_prefix[: verb_match.start()] if verb_match else clause_prefix
    toks = re.findall(r"[a-z0-9][a-z0-9_-]*", subj_text.lower())
    non_func = [t for t in toks if t not in _FUNCTION_WORDS and not t.isdigit()]
    if not non_func:
        return True
    return all(
        (t in _ANAPHORIC_OR_ATTRIBUTE_TOKENS or bool(_DOSE_VOL_ATTR_RE.match(t)))
        for t in non_func
    )


_SENTENCE_ABBREVIATIONS: frozenset[str] = frozenset({
    "al", "et al", "fig", "figs", "eq", "vs", "e.g", "i.e",
    "p", "pp", "no", "ref", "refs", "approx", "dr", "cf", "ca",
})

_SENTENCE_ABBR_ALT = "|".join(
    re.escape(a).replace(r"\ ", r"\s+")
    for a in sorted(_SENTENCE_ABBREVIATIONS, key=len, reverse=True)
)
_SENTENCE_ABBR_RE = re.compile(
    rf"(?<![A-Za-z0-9_])(?:{_SENTENCE_ABBR_ALT})$",
    re.IGNORECASE,
)

_SENTENCE_END_RE = re.compile(r"[.!?](?=\s|$)|\n")

_ATTRIBUTE_TOKEN_RE = re.compile(
    r"\b(?:v\d+|d\d+|d2cc|dmax|dmean|mean|median)\b",
    re.IGNORECASE,
)


def _attribute_tokens(text: str) -> set[str]:
    return {m.group(0).lower() for m in _ATTRIBUTE_TOKEN_RE.finditer(text)}


def _attributes_compatible(ans_attrs: frozenset[str], ev_attrs: frozenset[str]) -> bool:
    """E1 + E2b: Compatible if either has no attribute token, or both share at least one."""
    if ans_attrs and ev_attrs:
        return bool(ans_attrs & ev_attrs)
    return True


def _last_sentence_boundary(text: str, end_pos: int) -> int:
    last_end = 0
    for m in _SENTENCE_END_RE.finditer(text, 0, end_pos):
        if m.group(0) == "." and _SENTENCE_ABBR_RE.search(text[: m.start()]):
            continue
        last_end = m.end()
    return last_end


def _directly_preceding_sentence(text: str, sent_lo: int) -> str | None:
    if sent_lo <= 0:
        return None
    prev_end = sent_lo
    while prev_end > 0 and text[prev_end - 1] in " \t\r\n.!?":
        prev_end -= 1
    if prev_end <= 0:
        return None
    prev_lo = _last_sentence_boundary(text, prev_end)
    return text[prev_lo:prev_end]


def _extract_clause_context(
    text: str,
    start: int,
    end: int,
    *,
    entity_lexicon: dict[str, set[str]] | None = None,
) -> tuple[str, bool, bool, frozenset[str], frozenset[str]]:
    """Bind a number to the enclosing clause (B2.2); inherit earlier entity ONLY for unambiguous anaphora (C1, D1, E1, E2).

    Returns `(context_str, ambiguous_entity, anaphoric_unresolved, bound_entities, attribute_tokens)`.
    """
    lo = 0
    hi = len(text)
    for m in _CLAUSE_BOUNDARY_RE.finditer(text):
        if m.end() <= start:
            lo = m.end()
        elif m.start() >= end:
            hi = m.start()
            break
    snippet = text[lo:hi].lower()
    tokens = re.findall(r"[a-z0-9][a-z0-9_-]{1,}", snippet)
    filtered = [t for t in tokens if t not in _STOPWORDS and not t.isdigit()]
    ctx = " ".join(dict.fromkeys(filtered[:12]))
    ambiguous = False
    unresolved = False

    # E2b: compute bound_entities and attribute_tokens from full text before truncation
    own_entities = _canonical_entities(snippet, entity_lexicon)
    bound_entities: set[str] = set(own_entities)
    attr_tokens: set[str] = _attribute_tokens(snippet)

    # C1 + D1 + E1 + E2: Inherit earlier entity ONLY if the clause has no lexicon entity
    # and its subject span is purely anaphoric. Check earlier in the same sentence first;
    # if none found, check the directly preceding sentence only (never further back).
    if not own_entities:
        clause_prefix = text[lo:start]
        if _subject_span_is_anaphoric(clause_prefix):
            sent_lo = _last_sentence_boundary(text, start)
            prior_ents: set[str] = set()
            if sent_lo < lo:
                prior = text[sent_lo:lo].lower()
                prior_ents = _canonical_entities(prior, entity_lexicon)
                if len(prior_ents) == 1:
                    bound_entities.update(prior_ents)
                    attr_tokens.update(_attribute_tokens(prior))
                    prior_toks = re.findall(r"[a-z0-9][a-z0-9_-]{1,}", prior)
                    prior_filtered = [t for t in prior_toks if t not in _STOPWORDS and not t.isdigit()]
                    ctx = " ".join(dict.fromkeys((filtered + prior_filtered)[:12]))
                elif len(prior_ents) >= 2:
                    ambiguous = True
            if not prior_ents:
                prev_sent = _directly_preceding_sentence(text, sent_lo)
                if prev_sent is not None:
                    prev_ents = _canonical_entities(prev_sent, entity_lexicon)
                    if len(prev_ents) == 1:
                        bound_entities.update(prev_ents)
                        attr_tokens.update(_attribute_tokens(prev_sent))
                        prev_toks = re.findall(r"[a-z0-9][a-z0-9_-]{1,}", prev_sent.lower())
                        prev_filtered = [t for t in prev_toks if t not in _STOPWORDS and not t.isdigit()]
                        ctx = " ".join(dict.fromkeys((filtered + prev_filtered)[:12]))
                    elif len(prev_ents) >= 2:
                        ambiguous = True
                    else:
                        unresolved = True
                else:
                    unresolved = True
    return ctx, ambiguous, unresolved, frozenset(bound_entities), frozenset(attr_tokens)


def _detect_prose_comparator(text: str, start: int, explicit_comp: str | None) -> str:
    if explicit_comp:
        return explicit_comp.replace("≤", "<=").replace("≥", ">=")
    prefix = text[max(0, start - 24):start]
    if _PROSE_LE_RE.search(prefix):
        return "<="
    if _PROSE_LT_RE.search(prefix):
        return "<"
    if _PROSE_GE_RE.search(prefix):
        return ">="
    if _PROSE_GT_RE.search(prefix):
        return ">"
    return "="


def _canonical_entities(ctx: str, lexicon: dict[str, set[str]] | None = None) -> set[str]:
    groups_map = lexicon if lexicon is not None else _ENTITY_CANONICAL_GROUPS
    toks = set(re.findall(r"[a-z0-9][a-z0-9_-]{1,}", ctx.lower()))
    groups: set[str] = set()
    for group_name, synonyms in groups_map.items():
        if toks & synonyms or group_name in toks:
            groups.add(group_name)
    return groups


def _entities_match(a: NumericQuantity, b: NumericQuantity) -> bool:
    """B2.3 + E2b: Require BOTH quantities to have bound lexicon entities AND intersect."""
    return bool(a.bound_entities and b.bound_entities and (a.bound_entities & b.bound_entities))


_GROUP_NOUN = r"(?:groups?|arms?|patients?|cohorts?|subjects?|men)"
_SPACER = r"(?:spacers?|hydrogel|spaceoar|balloon)"
_STUDY_GROUP_RE = re.compile(
    rf"(?P<control>\b(?:non-?|no[- ]|without\s+(?:an?\s+|the\s+)?(?:\w+\s+)?){_SPACER}\b(?:\s+{_GROUP_NOUN}\b)?"
    rf"|\b(?:control|placebo)\s+{_GROUP_NOUN}\b|(?<=\bin\s)controls\b|(?<=\bthan\s)controls\b|(?<=\bwith\s)controls\b"
    rf"|(?<=\bto\s)controls\b|(?<=\bvs\s)controls\b|(?<=\bversus\s)controls\b|(?<=\bthe\s)controls\b"
    rf"|(?<=\bthan\s)control\b|(?<=\bvs\s)control\b|(?<=\bversus\s)control\b)"
    rf"|(?P<intervention>\b(?:{_SPACER}|treatment|intervention|experimental)\s+(?:\w+\s+)?{_GROUP_NOUN}\b"
    rf"|\b(?:with|received|receiving)\s+(?:an?\s+|the\s+)?(?:\w+\s+)?{_SPACER}\b"
    rf"|\b{_SPACER}(?=\s+(?:and|or|vs\.?|versus)\s+(?:the\s+)?control))",
    re.IGNORECASE,
)
_GROUP_SEGMENT_RE = re.compile(r";|\n|\b(?:while|whereas|but)\b|[.!?](?=\s|$)", re.IGNORECASE)
_COMPARISON_RE = re.compile(r"\b(?:vs|versus|than|compared\s+(?:with|to)|relative\s+to|unlike)\b", re.IGNORECASE)
_LEADING_COMPARISON_RE = re.compile(
    r"\b(?:compared\s+(?:with|to)|relative\s+to|unlike|than|vs\.?|versus)\s+(?:(?:the|a|an|in)\s+)*$", re.IGNORECASE
)


def _group_mentions(text: str) -> list[tuple[int, str]]:
    return [(m.start(), str(m.lastgroup)) for m in _STUDY_GROUP_RE.finditer(text)]


def _single_group(text: str) -> str | None:
    groups = {g for _, g in _group_mentions(text)}
    return groups.pop() if len(groups) == 1 else None


def _subject_group(text: str) -> str | None:
    """First group mentioned that is not the reference side of a comparison (`than X`, `compared with X`)."""
    for pos, group in _group_mentions(text):
        if not _LEADING_COMPARISON_RE.search(text[:pos]):
            return group
    return None


def _groups_compatible(a: NumericQuantity, b: NumericQuantity) -> bool:
    """K1: Conflict only when both quantities are bound to different study groups."""
    return a.study_group is None or b.study_group is None or a.study_group == b.study_group


def _assign_study_groups(
    text: str, quantities: list[NumericQuantity], spans: list[tuple[int, int]]
) -> None:
    """K1: Bind quantities to a study group only where the wording is unambiguous; otherwise leave None."""
    if not _STUDY_GROUP_RE.search(text):
        return
    # Abbreviation periods ("vs.") are not segment ends
    cuts = [0]
    for m in _GROUP_SEGMENT_RE.finditer(text):
        if m.group(0) == "." and _SENTENCE_ABBR_RE.search(text[: m.start()]):
            continue
        cuts.append(m.end())
    cuts.append(len(text) + 1)
    items = sorted(zip(spans, quantities, strict=True), key=lambda it: it[0])
    for lo, hi in pairwise(cuts):
        segment = text[lo:hi]
        mentions = _group_mentions(segment)
        if not mentions:
            continue
        by_dim: dict[str, list[NumericQuantity]] = {}
        for (start, _), q in items:
            if lo <= start < hi:
                by_dim.setdefault(q.dimension, []).append(q)
        groups = [g for _, g in mentions]
        for qs in by_dim.values():
            if len(set(groups)) == 1:
                if len(qs) == 1 or not _COMPARISON_RE.search(segment):
                    for q in qs:
                        q.study_group = groups[0]
            elif len(groups) == 2 and len(qs) == 2 and not _LEADING_COMPARISON_RE.search(segment[: mentions[0][0]]):
                for q, group in zip(qs, groups, strict=True):
                    q.study_group = group


def _comparators_compatible(ans_comp: str, gold_comp: str) -> bool:
    """B3.2: `=` matches only `=`; `<`/`<=` match `<`/`<=`; `>`/`>=` match `>`/`>=`."""
    a = ans_comp.replace("≤", "<=").replace("≥", ">=").strip() or "="
    g = gold_comp.replace("≤", "<=").replace("≥", ">=").strip() or "="
    if g == "=":
        return a == "="
    if g in {"<", "<="}:
        return a in {"<", "<="}
    if g in {">", ">="}:
        return a in {">", ">="}
    return a == g


def _extract_custom_unit_quantities(
    text: str,
    unit_lexicon: dict[str, Any],
    occupied_spans: list[tuple[int, int]],
    *,
    entity_lexicon: dict[str, set[str]] | None = None,
) -> list[NumericQuantity]:
    """G2 + H1 + H2: Extract quantities matching an optional unit_lexicon (currency + magnitudes).

    Supports:
    - per-alias `prefix_aliases` (falling back to `prefix_ok: true` when `prefix_aliases` is absent);
    - case-sensitive attached `compact_magnitudes` (e.g. `$4.2B`, `4.2bn USD`);
    - strict no-truncation guard so `$4.2X` extracts nothing instead of `$4`.
    Does not claim spans already occupied by built-in patterns. Numbers followed by a magnitude
    word but no unit alias stay unextracted.
    """
    units_cfg = unit_lexicon.get("units") or {}
    if not units_cfg:
        return []
    mag_map = {str(k).lower(): float(v) for k, v in (unit_lexicon.get("magnitudes") or {}).items()}
    compact_map = {str(k): float(v) for k, v in (unit_lexicon.get("compact_magnitudes") or {}).items()}

    suffix_aliases: dict[str, tuple[str, str]] = {}
    prefix_aliases: dict[str, tuple[str, str]] = {}
    for canonical_key, spec in units_cfg.items():
        if not isinstance(spec, dict):
            continue
        dim = str(spec.get("dimension") or f"unit_{str(canonical_key).lower()}")
        alias_list = list(spec.get("aliases") or [])
        if str(canonical_key).lower() not in {str(a).lower() for a in alias_list}:
            alias_list.append(str(canonical_key))
        for a in alias_list:
            a_low = str(a).lower()
            if a_low:
                suffix_aliases[a_low] = (str(canonical_key), dim)

        if "prefix_aliases" in spec and spec.get("prefix_aliases") is not None:
            for a in spec["prefix_aliases"]:
                a_low = str(a).lower()
                if a_low:
                    prefix_aliases[a_low] = (str(canonical_key), dim)
        elif bool(spec.get("prefix_ok", False)):
            for a in alias_list:
                a_low = str(a).lower()
                if a_low:
                    prefix_aliases[a_low] = (str(canonical_key), dim)

    if not suffix_aliases and not prefix_aliases:
        return []

    def _overlaps(s: int, e: int) -> bool:
        return any(not (e <= os_ or s >= oe) for os_, oe in occupied_spans)

    mag_alt = "|".join(re.escape(m) for m in sorted(mag_map, key=len, reverse=True))
    cmag_alt = "|".join(re.escape(m) for m in sorted(compact_map, key=len, reverse=True))

    extracted: list[NumericQuantity] = []

    # 1. Suffix form: <number>[<compact_mag> | <spaced_mag>] <alias>
    if suffix_aliases:
        suffix_alt = "|".join(
            re.escape(a).replace(r"\ ", r"\s+") for a in sorted(suffix_aliases, key=len, reverse=True)
        )
        suffix_mag_branches: list[str] = []
        if cmag_alt:
            suffix_mag_branches.append(rf"(?P<cmag>(?-i:{cmag_alt}))(?![A-Za-z0-9_])\s*")
        if mag_alt:
            suffix_mag_branches.append(rf"(?![.,]\d|[A-Za-z])\s+(?P<mag>{mag_alt})(?![A-Za-z0-9_])\s*")
        suffix_mag_branches.append(r"(?![.,]\d)\s*")
        suffix_mid = "(?:" + "|".join(suffix_mag_branches) + ")"
        suffix_re = re.compile(
            rf"(?<![A-Za-z0-9_])"
            rf"(?P<comp><=|>=|<|>|≤|≥)?\s*"
            rf"(?P<value>\d+(?:,\d{{3}})*(?:\.\d+)?)"
            rf"{suffix_mid}"
            rf"(?P<alias>{suffix_alt})"
            rf"(?![A-Za-z0-9_/])",
            re.IGNORECASE,
        )
        for match in suffix_re.finditer(text):
            if _overlaps(match.start(), match.end()):
                continue
            raw_val = match.group("value").replace(",", "")
            try:
                val = float(raw_val)
            except ValueError:
                continue
            gd = match.groupdict()
            cmag_tok = gd.get("cmag")
            mag_tok = gd.get("mag")
            if cmag_tok:
                mult = compact_map[cmag_tok]
                mag_label = cmag_tok
            elif mag_tok:
                mult = mag_map.get(mag_tok.lower(), 1.0)
                mag_label = mag_tok
            else:
                mult = 1.0
                mag_label = None
            alias_key = re.sub(r"\s+", " ", match.group("alias").lower())
            canonical_unit, dim = suffix_aliases[alias_key]
            comp = _detect_prose_comparator(text, match.start(), match.group("comp"))
            ctx, ambig, unres, bound_ents, attrs = _extract_clause_context(
                text, match.start(), match.end(), entity_lexicon=entity_lexicon
            )
            occupied_spans.append((match.start(), match.end()))
            extracted.append(
                NumericQuantity(
                    value=val,
                    unit=f"{mag_label} {match.group('alias')}" if mag_label else match.group("alias"),
                    canonical_value=val * mult,
                    canonical_unit=canonical_unit,
                    dimension=dim,
                    entity_context=ctx,
                    raw_text=match.group(0).strip(),
                    comparator=comp,
                    ambiguous_entity=ambig,
                    anaphoric_unresolved=unres,
                    bound_entities=bound_ents,
                    attribute_tokens=attrs,
                )
            )

    # 2. Prefix form (prefix_aliases only): <alias><number>[<compact_mag> | <spaced_mag>]
    if prefix_aliases:
        prefix_alt = "|".join(
            re.escape(a).replace(r"\ ", r"\s+") for a in sorted(prefix_aliases, key=len, reverse=True)
        )
        prefix_tail_branches: list[str] = []
        if cmag_alt:
            prefix_tail_branches.append(rf"(?P<cmag>(?-i:{cmag_alt}))(?![A-Za-z0-9_/])")
        if mag_alt:
            prefix_tail_branches.append(rf"(?![.,]\d|[A-Za-z])\s+(?P<mag>{mag_alt})(?![A-Za-z0-9_/])")
        prefix_tail_branches.append(r"(?![.,]\d|[A-Za-z0-9_/])")
        prefix_tail = "(?:" + "|".join(prefix_tail_branches) + ")"
        prefix_re = re.compile(
            rf"(?<![A-Za-z0-9_])"
            rf"(?P<comp><=|>=|<|>|≤|≥)?\s*"
            rf"(?P<alias>{prefix_alt})\s*"
            rf"(?P<value>\d+(?:,\d{{3}})*(?:\.\d+)?)"
            rf"{prefix_tail}",
            re.IGNORECASE,
        )
        for match in prefix_re.finditer(text):
            if _overlaps(match.start(), match.end()):
                continue
            raw_val = match.group("value").replace(",", "")
            try:
                val = float(raw_val)
            except ValueError:
                continue
            gd = match.groupdict()
            cmag_tok = gd.get("cmag")
            mag_tok = gd.get("mag")
            if cmag_tok:
                mult = compact_map[cmag_tok]
                mag_label = cmag_tok
            elif mag_tok:
                mult = mag_map.get(mag_tok.lower(), 1.0)
                mag_label = mag_tok
            else:
                mult = 1.0
                mag_label = None
            alias_key = re.sub(r"\s+", " ", match.group("alias").lower())
            canonical_unit, dim = prefix_aliases[alias_key]
            comp = _detect_prose_comparator(text, match.start(), match.group("comp"))
            ctx, ambig, unres, bound_ents, attrs = _extract_clause_context(
                text, match.start(), match.end(), entity_lexicon=entity_lexicon
            )
            occupied_spans.append((match.start(), match.end()))
            extracted.append(
                NumericQuantity(
                    value=val,
                    unit=f"{mag_label} {match.group('alias')}" if mag_label else match.group("alias"),
                    canonical_value=val * mult,
                    canonical_unit=canonical_unit,
                    dimension=dim,
                    entity_context=ctx,
                    raw_text=match.group(0).strip(),
                    comparator=comp,
                    ambiguous_entity=ambig,
                    anaphoric_unresolved=unres,
                    bound_entities=bound_ents,
                    attribute_tokens=attrs,
                )
            )

    return extracted


def _extract_quantities_with_spans(
    text: str,
    *,
    entity_lexicon: dict[str, set[str]] | None = None,
    unit_lexicon: dict[str, Any] | None = None,
) -> tuple[list[NumericQuantity], list[tuple[int, int]]]:
    """Internal helper returning `(quantities, occupied_spans)`."""
    if not text:
        return [], []
    found: list[NumericQuantity] = []
    occupied_spans: list[tuple[int, int]] = []

    def _overlaps(s: int, e: int) -> bool:
        return any(not (e <= os_ or s >= oe) for os_, oe in occupied_spans)

    for match in RANGE_QUANTITY_RE.finditer(text):
        lo_val = float(match.group("low").replace(",", ""))
        hi_val = float(match.group("high").replace(",", ""))
        unit = match.group("unit")
        c_lo, c_unit, dim = normalize_quantity(lo_val, unit)
        c_hi, _, _ = normalize_quantity(hi_val, unit)
        ctx, ambig, unres, bound_ents, attrs = _extract_clause_context(
            text, match.start(), match.end(), entity_lexicon=entity_lexicon
        )
        occupied_spans.append((match.start(), match.end()))
        found.append(
            NumericQuantity(
                value=lo_val,
                unit=unit,
                canonical_value=c_lo,
                canonical_unit=c_unit,
                dimension=dim,
                entity_context=ctx,
                raw_text=match.group(0),
                range_high=hi_val,
                canonical_range_high=c_hi,
                ambiguous_entity=ambig,
                anaphoric_unresolved=unres,
                bound_entities=bound_ents,
                attribute_tokens=attrs,
            )
        )

    for match in QUANTITY_RE.finditer(text):
        if _overlaps(match.start(), match.end()):
            continue
        raw_val = match.group("value").replace(",", "")
        unit = match.group("unit")
        comp = _detect_prose_comparator(text, match.start(), match.group("comp"))
        try:
            val = float(raw_val)
        except ValueError:
            continue
        c_val, c_unit, dim = normalize_quantity(val, unit)
        ctx, ambig, unres, bound_ents, attrs = _extract_clause_context(
            text, match.start(), match.end(), entity_lexicon=entity_lexicon
        )
        occupied_spans.append((match.start(), match.end()))
        found.append(
            NumericQuantity(
                value=val,
                unit=unit,
                canonical_value=c_val,
                canonical_unit=c_unit,
                dimension=dim,
                entity_context=ctx,
                raw_text=match.group(0).strip(),
                comparator=comp,
                ambiguous_entity=ambig,
                anaphoric_unresolved=unres,
                bound_entities=bound_ents,
                attribute_tokens=attrs,
            )
        )

    for match in CLINICAL_STAT_RE.finditer(text):
        if _overlaps(match.start(), match.end()):
            continue
        label = match.group("label").lower()
        comp = (match.group("comp") or "=").replace(":", "=").replace("≤", "<=").replace("≥", ">=")
        if label in {"n", "p"} and not match.group("comp"):
            continue
        val = float(match.group("value"))
        dim = f"stat_{label.split('-')[0]}"
        ctx, ambig, unres, bound_ents, attrs = _extract_clause_context(
            text, match.start(), match.end(), entity_lexicon=entity_lexicon
        )
        occupied_spans.append((match.start(), match.end()))
        found.append(
            NumericQuantity(
                value=val,
                unit=label,
                canonical_value=val,
                canonical_unit=label,
                dimension=dim,
                entity_context=ctx,
                raw_text=match.group(0).strip(),
                comparator=comp,
                ambiguous_entity=ambig,
                anaphoric_unresolved=unres,
                bound_entities=bound_ents,
                attribute_tokens=attrs,
            )
        )

    for match in RATIO_DECIMAL_RE.finditer(text):
        if _overlaps(match.start(), match.end()):
            continue
        val = float(match.group("value"))
        ctx, ambig, unres, bound_ents, attrs = _extract_clause_context(
            text, match.start(), match.end(), entity_lexicon=entity_lexicon
        )
        occupied_spans.append((match.start(), match.end()))
        found.append(
            NumericQuantity(
                value=val,
                unit="decimal",
                canonical_value=val,
                canonical_unit="ratio",
                dimension="ratio",
                entity_context=ctx,
                raw_text=match.group(0),
                ambiguous_entity=ambig,
                anaphoric_unresolved=unres,
                bound_entities=bound_ents,
                attribute_tokens=attrs,
            )
        )

    if unit_lexicon:
        found.extend(
            _extract_custom_unit_quantities(
                text,
                unit_lexicon,
                occupied_spans,
                entity_lexicon=entity_lexicon,
            )
        )

    _assign_study_groups(text, found, occupied_spans)
    for q, (start, end) in zip(found, occupied_spans, strict=True):
        _attach_wording(text, q, start, end)
    return found, occupied_spans


_STATEMENT_CHARS = 250
_NEAR_WORDS = 4
_MIN_SHARED_WORDS = 3
_WORD_RE = re.compile(r"[a-z][a-z0-9-]*")
_STATEMENT_END_RE = re.compile(r"[.!?](?=\s|$)")
_NEGATED_VALUE_RE = re.compile(r"\b(?:not|never)\s+(?:\w+\s+){0,4}$", re.IGNORECASE)


def _content_words(text: str) -> list[str]:
    return [
        w.rstrip("s")
        for w in _WORD_RE.findall(text.lower())
        if w not in _STOPWORDS and w not in _FUNCTION_WORDS and (len(w) > 2 or _DOSE_VOL_ATTR_RE.match(w))
    ]


def _attach_wording(text: str, q: NumericQuantity, start: int, end: int) -> None:
    """L1: Record the words of the statement around a number, at most 250 characters each way.

    A line break does not end a statement, because text from PDFs breaks lines mid-sentence.
    A statement without its own subject ("It was 4%") also takes the statement before it.
    """
    lo, hi = max(0, start - _STATEMENT_CHARS), min(len(text), end + _STATEMENT_CHARS)
    previous = lo
    for m in _STATEMENT_END_RE.finditer(text, lo, hi):
        if _SENTENCE_ABBR_RE.search(text[max(0, m.start() - 10) : m.start()]):
            continue
        if m.end() <= start:
            previous, lo = lo, m.end()
        elif m.start() >= end:
            hi = m.start()
            break
    q.negated = bool(_NEGATED_VALUE_RE.search(text[lo:start]))
    if _subject_span_is_anaphoric(text[lo:start]):
        lo = previous
    before, after = _content_words(text[lo:start]), _content_words(text[end:hi])
    q.statement_words = frozenset(before + after)
    q.words_before = frozenset(before[-_NEAR_WORDS:])
    q.words_after = frozenset(after[:_NEAR_WORDS])


def _near_score(a: NumericQuantity, b: NumericQuantity) -> int:
    """L1: Shared words next to both numbers. Words on the same side count twice."""
    return (
        len((a.words_before | a.words_after) & (b.words_before | b.words_after))
        + len(a.words_before & b.words_before)
        + len(a.words_after & b.words_after)
    )


def _same_kind(q: NumericQuantity, ev: NumericQuantity) -> bool:
    return q.dimension == ev.dimension or {q.dimension, ev.dimension} <= _COMPATIBLE_DOSE_DIMS


def _same_subject(q: NumericQuantity, ev: NumericQuantity) -> bool:
    """L1: Same kind of number, no study-group conflict, and the same lexicon entity if the answer names one (B2.3)."""
    return _same_kind(q, ev) and _groups_compatible(q, ev) and (not q.bound_entities or _entities_match(q, ev))


def _wording_covers(q: NumericQuantity, ev: NumericQuantity) -> bool:
    """L1: For a number without a lexicon entity, the evidence must repeat at least half of its statement's words."""
    if q.negated != ev.negated:
        return False
    if q.bound_entities:
        return True
    if (
        q.ambiguous_entity
        or ev.ambiguous_entity
        or ev.anaphoric_unresolved
        or not _attributes_compatible(q.attribute_tokens, ev.attribute_tokens)
        or not _comparators_compatible(q.comparator, ev.comparator)
    ):
        return False
    shared = len(q.statement_words & ev.statement_words)
    return shared >= _MIN_SHARED_WORDS and 2 * shared >= len(q.statement_words)


def _is_supported(q: NumericQuantity, pool: list[NumericQuantity], rel_tol: float) -> bool:
    """L1: The evidence gives this value for this subject, and no other value there fits the nearby words better."""
    fits: list[int] = []
    rivals: list[int] = []
    for ev in pool:
        if not _same_subject(q, ev):
            continue
        if not _values_match(q, ev, rel_tol=rel_tol):
            if q.negated == ev.negated:
                rivals.append(_near_score(q, ev))
        elif _wording_covers(q, ev):
            fits.append(_near_score(q, ev))
    return bool(fits) and max(fits) >= max(rivals, default=0) and (bool(q.bound_entities) or max(fits) >= 2)


def extract_quantities(
    text: str,
    *,
    entity_lexicon: dict[str, set[str]] | None = None,
    unit_lexicon: dict[str, Any] | None = None,
) -> list[NumericQuantity]:
    """Extract all `(value, unit, clause_context, comparator)` tuples, ranges, and clinical stats."""
    found, _ = _extract_quantities_with_spans(
        text,
        entity_lexicon=entity_lexicon,
        unit_lexicon=unit_lexicon,
    )
    return found


def _is_refuted_in_answer(answer: str, q: NumericQuantity) -> bool:
    if not answer or not q.raw_text:
        return False
    for match in re.finditer(re.escape(q.raw_text), answer, re.IGNORECASE):
        lo = max(answer.rfind(".", 0, match.start()), answer.rfind("\n", 0, match.start()))
        lo = 0 if lo < 0 else lo + 1
        hi_dot = answer.find(".", match.end())
        hi_nl = answer.find("\n", match.end())
        candidates = [x for x in (hi_dot, hi_nl) if x >= 0]
        hi = min(candidates) if candidates else len(answer)
        sentence = answer[lo:hi]
        if _REFUTATION_RE.search(sentence):
            return True
    return False


def _values_match(a: NumericQuantity, b: NumericQuantity, rel_tol: float = 0.01) -> bool:
    if a.canonical_range_high is not None and b.canonical_range_high is None:
        lo = a.canonical_value * (1.0 - rel_tol) - 1e-6
        hi = a.canonical_range_high * (1.0 + rel_tol) + 1e-6
        return lo <= b.canonical_value <= hi
    if b.canonical_range_high is not None and a.canonical_range_high is None:
        lo = b.canonical_value * (1.0 - rel_tol) - 1e-6
        hi = b.canonical_range_high * (1.0 + rel_tol) + 1e-6
        return lo <= a.canonical_value <= hi
    if a.canonical_range_high is not None and b.canonical_range_high is not None:
        return math.isclose(a.canonical_value, b.canonical_value, rel_tol=rel_tol, abs_tol=1e-6) and math.isclose(
            a.canonical_range_high, b.canonical_range_high, rel_tol=rel_tol, abs_tol=1e-6
        )
    return math.isclose(a.canonical_value, b.canonical_value, rel_tol=rel_tol, abs_tol=1e-6)


def _quantities_match(
    a: NumericQuantity,
    b: NumericQuantity,
    rel_tol: float = 0.01,
    *,
    require_entity_compat: bool = True,
) -> bool:
    if a.dimension != b.dimension or not _groups_compatible(a, b):
        return False
    if require_entity_compat and not _entities_match(a, b):
        return False
    return _values_match(a, b, rel_tol=rel_tol)


def _exact_dose_value_match(
    a: NumericQuantity,
    b: NumericQuantity,
    rel_tol: float = 0.01,
    *,
    require_entity_compat: bool = True,
) -> bool:
    if a.dimension not in _COMPATIBLE_DOSE_DIMS or b.dimension not in _COMPATIBLE_DOSE_DIMS:
        return False
    if not _groups_compatible(a, b):
        return False
    if require_entity_compat and not _entities_match(a, b):
        return False
    return _values_match(a, b, rel_tol=rel_tol)


def gold_fact_coverage(
    gold_facts: list[GoldFact],
    *,
    entity_lexicon: dict[str, set[str]] | None = None,
) -> list[str]:
    """G1: Return sorted, de-duplicated `fact.entity` values that map to no lexicon group."""
    uncovered: set[str] = set()
    for fact in gold_facts:
        fact_ctx = f"{fact.entity} {fact.attribute}".lower()
        if not _canonical_entities(fact_ctx, entity_lexicon):
            uncovered.add(fact.entity)
    return sorted(uncovered)


def evaluate_gold_facts(
    answer: str,
    gold_facts: list[GoldFact],
    *,
    entity_lexicon: dict[str, set[str]] | None = None,
    unit_lexicon: dict[str, Any] | None = None,
) -> tuple[float | None, float | None, float | None]:
    """Score answer-level quantitative accuracy against structured `GoldFact`s (B2.4, B3, G1, G2).

    Returns `(gold_fact_recall, gold_fact_precision, critical_numeric_error_rate)`.
    """
    recall, precision, crit_rate, _, _, _ = _evaluate_gold_facts_detailed(
        answer, gold_facts, entity_lexicon=entity_lexicon, unit_lexicon=unit_lexicon
    )
    return (recall, precision, crit_rate)


_BRACKET_CIT_RE = re.compile(r"\[[^\[\]]*\]")
_PAGE_REF_RE = re.compile(r"\bpp?\.\s*\d+(?:\s*[-–—]\s*\d+)?\b", re.IGNORECASE)
_NUMERIC_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])\d+(?:,\d{3})*(?:\.\d+)?(?![A-Za-z0-9_])")


def _clause_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    lo = 0
    for m in _CLAUSE_BOUNDARY_RE.finditer(text):
        if m.start() > lo:
            spans.append((lo, m.start()))
        lo = m.end()
    if lo < len(text):
        spans.append((lo, len(text)))
    return spans


def _has_unconsumed_numeric_token(
    text: str,
    clause_lo: int,
    clause_hi: int,
    occupied_spans: list[tuple[int, int]],
) -> bool:
    """H3: True iff the clause contains a digit run outside occupied_spans, years 1900-2100, citations, and page refs."""
    ignored: list[tuple[int, int]] = list(occupied_spans)
    for m in _BRACKET_CIT_RE.finditer(text, clause_lo, clause_hi):
        ignored.append((m.start(), m.end()))
    for m in _PAGE_REF_RE.finditer(text, clause_lo, clause_hi):
        ignored.append((m.start(), m.end()))

    for m in _NUMERIC_TOKEN_RE.finditer(text, clause_lo, clause_hi):
        ms, me = m.start(), m.end()
        if any(not (me <= os_ or ms >= oe) for os_, oe in ignored):
            continue
        tok = m.group(0)
        if re.fullmatch(r"\d{4}", tok) and 1900 <= int(tok) <= 2100:
            continue
        return True
    return False


def _evaluate_gold_facts_detailed(
    answer: str,
    gold_facts: list[GoldFact],
    *,
    entity_lexicon: dict[str, set[str]] | None = None,
    unit_lexicon: dict[str, Any] | None = None,
) -> tuple[float | None, float | None, float | None, int, int, int]:
    if not gold_facts:
        return (None, None, None, 0, 0, 0)

    covered_facts: list[tuple[GoldFact, NumericQuantity]] = []
    uncovered_count = 0
    for fact in gold_facts:
        fact_ctx = f"{fact.entity} {fact.attribute}".lower()
        fact_entities = frozenset(_canonical_entities(fact_ctx, entity_lexicon))
        if not fact_entities:
            uncovered_count += 1
            continue
        f_val, f_unit, f_dim = normalize_quantity(fact.value, fact.unit, unit_lexicon=unit_lexicon)
        covered_facts.append(
            (
                fact,
                NumericQuantity(
                    value=fact.value,
                    unit=fact.unit,
                    canonical_value=f_val,
                    canonical_unit=f_unit,
                    dimension=f_dim,
                    entity_context=fact_ctx,
                    raw_text=f"{fact.value} {fact.unit}",
                    comparator=fact.comparator,
                    bound_entities=fact_entities,
                    attribute_tokens=frozenset(_attribute_tokens(fact_ctx)),
                    study_group=_single_group(fact_ctx),
                ),
            )
        )

    if not covered_facts:
        return (None, None, None, 0, uncovered_count, 0)

    ans_quantities, occupied_spans = _extract_quantities_with_spans(
        answer, entity_lexicon=entity_lexicon, unit_lexicon=unit_lexicon
    )
    clauses_with_entities: list[tuple[int, int, set[str]]] = [
        (lo, hi, _canonical_entities(answer[lo:hi], entity_lexicon))
        for lo, hi in _clause_spans(answer)
    ]

    matched_facts = 0
    wrong_facts = 0
    unparsed_count = 0
    used_ans_indices: set[int] = set()

    for fact, fact_q in covered_facts:
        hit = False
        entity_dim_matched_indices: list[int] = []
        for idx, aq in enumerate(ans_quantities):
            same_dim = (aq.dimension == fact_q.dimension) or (
                aq.dimension in _COMPATIBLE_DOSE_DIMS and fact_q.dimension in _COMPATIBLE_DOSE_DIMS
            )
            if not same_dim:
                continue
            if not _entities_match(aq, fact_q) or not _groups_compatible(aq, fact_q):
                continue
            entity_dim_matched_indices.append(idx)
            if _values_match(aq, fact_q, rel_tol=fact.tolerance) and _comparators_compatible(
                aq.comparator, fact_q.comparator
            ):
                hit = True
                used_ans_indices.add(idx)
                break

        if hit:
            matched_facts += 1
        elif entity_dim_matched_indices:
            wrong_facts += 1
            used_ans_indices.update(entity_dim_matched_indices)
        else:
            # H3(c): Check if any clause bound to fact's entity has an unconsumed numeric token
            has_unparsed = any(
                bool(c_ents & fact_q.bound_entities)
                and _has_unconsumed_numeric_token(answer, c_lo, c_hi, occupied_spans)
                for c_lo, c_hi, c_ents in clauses_with_entities
            )
            if has_unparsed:
                unparsed_count += 1

    verifiable_count = len(covered_facts) - unparsed_count
    unrelated_count = len(ans_quantities) - len(used_ans_indices)
    if verifiable_count <= 0:
        return (None, None, None, unrelated_count, uncovered_count, unparsed_count)

    recall = round(matched_facts / verifiable_count, 4)
    precision = (
        round(matched_facts / (matched_facts + wrong_facts), 4)
        if (matched_facts + wrong_facts) > 0
        else None
    )
    crit_rate = round(wrong_facts / verifiable_count, 4)
    return (recall, precision, crit_rate, unrelated_count, uncovered_count, unparsed_count)


def audit_numeric_fidelity(
    answer: str,
    retrieved_chunks: list[RetrievedChunk],
    *,
    citations_used: list[int] | None = None,
    reference_answer: str | None = None,
    refuted_traps: list[str] | None = None,
    gold_facts: list[GoldFact] | None = None,
    entity_lexicon: dict[str, set[str]] | None = None,
    unit_lexicon: dict[str, Any] | None = None,
    rel_tol: float = 0.01,
) -> NumericAuditResult:
    """Verify answer quantities with positive entity-binding (B2): supported, contradicted, or unverified."""
    gf_recall, gf_precision, gf_crit, gf_unrelated, gf_uncovered, gf_unparsed = _evaluate_gold_facts_detailed(
        answer, gold_facts or [], entity_lexicon=entity_lexicon, unit_lexicon=unit_lexicon
    )

    ans_quantities = extract_quantities(answer, entity_lexicon=entity_lexicon, unit_lexicon=unit_lexicon)
    ref_quantities = (
        extract_quantities(reference_answer, entity_lexicon=entity_lexicon, unit_lexicon=unit_lexicon)
        if reference_answer
        else []
    )

    if not ans_quantities:
        empty_answer_with_expected = (not (answer or "").strip()) and bool(
            (gold_facts and gf_uncovered < len(gold_facts)) or ref_quantities
        )
        return NumericAuditResult(
            numeric_fidelity_rate=0.0 if empty_answer_with_expected else None,
            hard_numeric_contradiction_count=0,
            total_answer_quantities=0,
            supported_quantities=0,
            numeric_unverified_count=0,
            gold_fact_recall=gf_recall,
            gold_fact_precision=gf_precision,
            critical_numeric_error_rate=gf_crit,
            gold_fact_unrelated_answer_numbers=gf_unrelated,
            gold_fact_uncovered_count=gf_uncovered,
            gold_fact_unparsed_count=gf_unparsed,
        )

    cited_pool: list[RetrievedChunk] = []
    if citations_used:
        chunk_by_rank = {c.rank: c for c in retrieved_chunks}
        for idx in citations_used:
            if idx in chunk_by_rank:
                cited_pool.append(chunk_by_rank[idx])
    evidence_chunks = cited_pool if cited_pool else retrieved_chunks

    evidence_quantities: list[NumericQuantity] = []
    for chunk in evidence_chunks:
        evidence_quantities.extend(
            extract_quantities(chunk.text, entity_lexicon=entity_lexicon, unit_lexicon=unit_lexicon)
        )
    all_retrieved_quantities: list[NumericQuantity] = []
    for chunk in retrieved_chunks:
        all_retrieved_quantities.extend(
            extract_quantities(chunk.text, entity_lexicon=entity_lexicon, unit_lexicon=unit_lexicon)
        )
    verification_pool = evidence_quantities + ref_quantities
    broad_pool = verification_pool + all_retrieved_quantities

    trap_quantities: list[NumericQuantity] = []
    for trap in refuted_traps or []:
        trap_quantities.extend(
            extract_quantities(str(trap), entity_lexicon=entity_lexicon, unit_lexicon=unit_lexicon)
        )

    supported_dims: set[str] = set()
    for q in ans_quantities:
        if _is_supported(q, verification_pool, rel_tol) or _is_supported(q, broad_pool, rel_tol):
            supported_dims.add(q.dimension)

    supported = 0
    evaluated_count = 0
    contradictions: list[dict[str, Any]] = []
    unverified: list[dict[str, Any]] = []

    for q in ans_quantities:
        if _is_supported(q, verification_pool, rel_tol) or _is_supported(q, broad_pool, rel_tol):
            supported += 1
            evaluated_count += 1
            continue

        # Exempt explicitly refuted/debunked false claims
        matches_trap = any(
            _quantities_match(q, tq, rel_tol=rel_tol, require_entity_compat=False)
            for tq in trap_quantities
        )
        if _is_refuted_in_answer(answer, q) and (matches_trap or q.dimension in supported_dims):
            continue

        evaluated_count += 1

        # D1.5 + E1 + E2b precedence: if value+dimension matches an ambiguous or unresolved anaphoric
        # evidence quantity with a compatible attribute, classify as unverified (never contradicted).
        if any(
            (ev.ambiguous_entity or ev.anaphoric_unresolved)
            and (
                ev.dimension == q.dimension
                or (ev.dimension in _COMPATIBLE_DOSE_DIMS and q.dimension in _COMPATIBLE_DOSE_DIMS)
            )
            and _values_match(q, ev, rel_tol=rel_tol)
            and _attributes_compatible(q.attribute_tokens, ev.attribute_tokens)
            for ev in broad_pool
        ):
            unverified.append(
                {
                    "answer_raw": q.raw_text,
                    "canonical": f"{q.canonical_value:g} {q.canonical_unit}",
                    "dimension": q.dimension,
                    "entity_context": q.entity_context,
                    "reason": "ambiguous_or_unresolved_anaphora",
                }
            )
            continue

        # L2: the value is in the evidence, but the wording does not show that it is the same statement
        if any(
            _same_subject(q, ev) and _values_match(q, ev, rel_tol=rel_tol)
            for ev in broad_pool
        ):
            unverified.append(
                {
                    "answer_raw": q.raw_text,
                    "canonical": f"{q.canonical_value:g} {q.canonical_unit}",
                    "dimension": q.dimension,
                    "entity_context": q.entity_context,
                    "reason": "value_found_context_differs",
                }
            )
            continue

        # Contradiction ONLY when same dimension AND positive entity match in lexicon
        same_dim_pos = [
            ev
            for ev in verification_pool
            if ev.dimension == q.dimension
            and _entities_match(q, ev)
            and _groups_compatible(q, ev)
        ]
        if same_dim_pos:
            best_conflict = min(same_dim_pos, key=lambda ev: abs(ev.canonical_value - q.canonical_value))
            contradictions.append(
                {
                    "answer_raw": q.raw_text,
                    "answer_canonical": f"{q.canonical_value:g} {q.canonical_unit}",
                    "evidence_raw": best_conflict.raw_text,
                    "evidence_canonical": f"{best_conflict.canonical_value:g} {best_conflict.canonical_unit}",
                    "dimension": q.dimension,
                    "entity_context": q.entity_context,
                }
            )
        else:
            # B2.3: Unknown entity or no positive lexicon match -> unverified (never supported!)
            unverified.append(
                {
                    "answer_raw": q.raw_text,
                    "canonical": f"{q.canonical_value:g} {q.canonical_unit}",
                    "dimension": q.dimension,
                    "entity_context": q.entity_context,
                    "reason": "value_found_context_differs"
                    if any(_same_kind(q, ev) and _values_match(q, ev, rel_tol=rel_tol) for ev in broad_pool)
                    else "value_not_found",
                }
            )

    denom = supported + len(contradictions)
    fidelity = round(supported / denom, 4) if denom > 0 else None
    return NumericAuditResult(
        numeric_fidelity_rate=fidelity,
        hard_numeric_contradiction_count=len(contradictions),
        total_answer_quantities=evaluated_count,
        supported_quantities=supported,
        numeric_unverified_count=len(unverified),
        contradictions=contradictions,
        unsupported=unverified,
        gold_fact_recall=gf_recall,
        gold_fact_precision=gf_precision,
        critical_numeric_error_rate=gf_crit,
        gold_fact_unrelated_answer_numbers=gf_unrelated,
        gold_fact_uncovered_count=gf_uncovered,
        gold_fact_unparsed_count=gf_unparsed,
    )
