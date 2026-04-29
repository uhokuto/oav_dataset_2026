#!/usr/bin/env python3
"""
Build a PubChem-enriched compound table from
vcf_ingredient_compounds_numeric_canonical_aggregated.csv.

What it does
------------
1. Reads the aggregated compound table produced from VCF data.
2. Normalizes compound names for PubChem lookup.
3. Queries PubChem PUG REST for CID, title, IUPAC name, molecular formula,
   canonical/isomeric SMILES, InChI, and InChIKey.
4. Optionally queries PubChem synonym endpoint for better matching context.
5. Infers a coarse structure category suitable for aroma interpretation.
6. Maps structure category to aroma profile labels.
7. Writes:
   - molecule master table (one row per unique compound)
   - enriched long table (original rows + PubChem/structure/aroma columns)
   - lookup log (query status)

Notes
-----
- PubChem does not directly return a ready-made label such as
  "lactone / terpene / pyrazine" for this task, so the script infers those
  labels from the resolved name, IUPAC name, and structural text.
- This is intentionally a research-oriented, explainable labeling pipeline.
- The script rate-limits PubChem calls to stay comfortably below the published
  usage guidance.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import unicodedata
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

import pandas as pd
import requests

ENCODING = "utf-8-sig"
PUBCHEM_BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
USER_AGENT = "oav-structure-aroma-builder/1.0"
MAX_CALLS_PER_SEC = 4.0  # keep below the published 5 req/sec guidance

# -----------------------------------------------------------------------------
# Name normalization
# -----------------------------------------------------------------------------
GREEK_MAP = {
    "α": "alpha",
    "β": "beta",
    "γ": "gamma",
    "δ": "delta",
    "ε": "epsilon",
    "ζ": "zeta",
    "η": "eta",
    "θ": "theta",
    "ι": "iota",
    "κ": "kappa",
    "λ": "lambda",
    "μ": "mu",
    "ν": "nu",
    "ξ": "xi",
    "ο": "omicron",
    "π": "pi",
    "ρ": "rho",
    "σ": "sigma",
    "τ": "tau",
    "υ": "upsilon",
    "φ": "phi",
    "χ": "chi",
    "ψ": "psi",
    "ω": "omega",
}

PUNCT_TRANSLATION = str.maketrans({
    "–": "-",
    "—": "-",
    "−": "-",
    "’": "'",
    "“": '"',
    "”": '"',
    "·": " ",
})

# Override at the compound level when aroma interpretation is well-known and
# more useful than the generic category-derived label.
MOLECULE_OVERRIDE: Dict[str, Dict[str, object]] = {
    "linalool": {
        "structure_category": "terpene",
        "aroma_primary": "floral",
        "aroma_secondary": "citrus",
        "aroma_tags": ["floral", "citrus", "herbal"],
        "structure_reason": "manual override: monoterpene alcohol commonly treated as terpene for aroma interpretation",
    },
    "limonene": {
        "structure_category": "terpene",
        "aroma_primary": "citrus",
        "aroma_secondary": "fresh",
        "aroma_tags": ["citrus", "fresh", "terpenic"],
        "structure_reason": "manual override: monoterpene hydrocarbon",
    },
    "alpha-pinene": {
        "structure_category": "terpene",
        "aroma_primary": "pine",
        "aroma_secondary": "fresh",
        "aroma_tags": ["pine", "fresh", "terpenic"],
        "structure_reason": "manual override: monoterpene hydrocarbon",
    },
    "beta-pinene": {
        "structure_category": "terpene",
        "aroma_primary": "pine",
        "aroma_secondary": "fresh",
        "aroma_tags": ["pine", "fresh", "terpenic"],
        "structure_reason": "manual override: monoterpene hydrocarbon",
    },
    "furaneol": {
        "structure_category": "furan",
        "aroma_primary": "caramel",
        "aroma_secondary": "sweet",
        "aroma_tags": ["caramel", "sweet", "heated"],
        "structure_reason": "manual override: furanone aroma compound interpreted under furan/heated-sweet bucket",
    },
    "diacetyl": {
        "structure_category": "ketone",
        "aroma_primary": "buttery",
        "aroma_secondary": "creamy",
        "aroma_tags": ["buttery", "creamy"],
        "structure_reason": "manual override: diketone with buttery aroma",
    },
    "vanillin": {
        "structure_category": "aldehyde",
        "aroma_primary": "vanilla",
        "aroma_secondary": "sweet",
        "aroma_tags": ["vanilla", "sweet", "phenolic"],
        "structure_reason": "manual override: aldehydic aromatic compound; labeled for interpretation",
    },
}

STRUCTURE_TO_AROMA: Dict[str, Dict[str, object]] = {
    "lactone": {"primary": "milky", "secondary": "creamy", "tags": ["milky", "creamy", "peach"]},
    "furan": {"primary": "caramel", "secondary": "sweet", "tags": ["caramel", "sweet", "heated"]},
    "pyrazine": {"primary": "roasted", "secondary": "nutty", "tags": ["roasted", "nutty", "earthy"]},
    "terpene": {"primary": "citrus", "secondary": "herbal", "tags": ["citrus", "herbal", "floral"]},
    "ester": {"primary": "fruity", "secondary": "sweet", "tags": ["fruity", "sweet"]},
    "aldehyde": {"primary": "green", "secondary": "fresh", "tags": ["green", "fresh", "citrus"]},
    "ketone": {"primary": "buttery", "secondary": "creamy", "tags": ["buttery", "creamy"]},
    "alcohol": {"primary": "fresh", "secondary": "mild", "tags": ["fresh", "mild"]},
    "acid": {"primary": "sour", "secondary": "sharp", "tags": ["sour", "sharp"]},
    "sulfur": {"primary": "sulfurous", "secondary": "savory", "tags": ["sulfurous", "savory", "meaty"]},
    "phenol": {"primary": "phenolic", "secondary": "smoky", "tags": ["phenolic", "smoky", "clove"]},
    "hydrocarbon": {"primary": "neutral", "secondary": "waxy", "tags": ["neutral", "waxy"]},
    "other": {"primary": "neutral", "secondary": "unclear", "tags": ["neutral"]},
}

# Order matters: more aroma-interpretable categories should be checked earlier.
NAME_PATTERNS: List[Tuple[str, List[str]]] = [
    ("pyrazine", [r"pyrazin"]),
    ("lactone", [r"lactone"]),
    ("furan", [r"furan", r"furaneol", r"furanone"]),
    ("sulfur", [r"thiol", r"thio", r"sulf", r"sulph", r"mercapt", r"disulf", r"trisulf"]),
    ("terpene", [r"terpene", r"terpen", r"pinene", r"limonene", r"linalool", r"myrcene", r"geraniol", r"nerol", r"citral", r"terpineol", r"caryophyllene", r"humulene"]),
    ("ester", [r"oate$", r"acetate$", r"butyrate$", r"propionate$", r"benzoate$", r"lactate$"]),
    ("aldehyde", [r"aldehyde", r"al$", r"enal$", r"anal$"]),
    ("ketone", [r"ketone", r"one$", r"dione$"]),
    ("alcohol", [r"ol$", r"alcohol"]),
    ("acid", [r"acid$", r"oic acid$"]),
    ("phenol", [r"phenol", r"guaiacol", r"eugenol", r"cresol"]),
]

SMILES_HINTS: List[Tuple[str, List[str]]] = [
    ("pyrazine", ["n1ccncc1", "n1cnccn1"]),
    ("furan", ["o1cccc1", "o1ccc(c)c1", "o1c(ccc1)"]),
    # lactones vary a lot; we use name/iupac first and then a broad carbonyl-ether ring hint.
    ("sulfur", ["S", "s"]),
]


# -----------------------------------------------------------------------------
# HTTP helpers
# -----------------------------------------------------------------------------
class RateLimiter:
    def __init__(self, max_calls_per_sec: float) -> None:
        self.interval = 1.0 / max_calls_per_sec
        self._last = 0.0

    def wait(self) -> None:
        now = time.monotonic()
        delta = now - self._last
        if delta < self.interval:
            time.sleep(self.interval - delta)
        self._last = time.monotonic()


class PubChemClient:
    def __init__(self, timeout: int = 20, max_retries: int = 3, calls_per_sec: float = MAX_CALLS_PER_SEC) -> None:
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT})
        self.timeout = timeout
        self.max_retries = max_retries
        self.rl = RateLimiter(calls_per_sec)
        self.property_cache: Dict[str, Optional[dict]] = {}
        self.synonym_cache: Dict[int, List[str]] = {}
        self.cid_cache: Dict[str, List[int]] = {}

    def _get_json(self, url: str) -> Optional[dict]:
        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                self.rl.wait()
                resp = self.session.get(url, timeout=self.timeout)
                if resp.status_code == 404:
                    return None
                if resp.status_code in {429, 500, 502, 503, 504}:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                resp.raise_for_status()
                return resp.json()
            except Exception as exc:  # pragma: no cover - runtime/network branch
                last_exc = exc
                time.sleep(1.0 * (attempt + 1))
        if last_exc:
            raise last_exc
        return None

    def search_cids(self, name: str) -> List[int]:
        if name in self.cid_cache:
            return self.cid_cache[name]
        quoted = requests.utils.quote(name, safe="")
        url = f"{PUBCHEM_BASE}/compound/name/{quoted}/cids/JSON"
        payload = self._get_json(url)
        cids = payload.get("IdentifierList", {}).get("CID", []) if payload else []
        self.cid_cache[name] = cids
        return cids

    def get_properties_by_cid(self, cid: int) -> Optional[dict]:
        key = f"cid:{cid}"
        if key in self.property_cache:
            return self.property_cache[key]
        props = "Title,IUPACName,MolecularFormula,CanonicalSMILES,IsomericSMILES,InChI,InChIKey"
        url = f"{PUBCHEM_BASE}/compound/cid/{cid}/property/{props}/JSON"
        payload = self._get_json(url)
        row = None
        if payload:
            rows = payload.get("PropertyTable", {}).get("Properties", [])
            row = rows[0] if rows else None
        self.property_cache[key] = row
        return row

    def get_properties_by_name(self, name: str) -> Optional[dict]:
        key = f"name:{name}"
        if key in self.property_cache:
            return self.property_cache[key]
        quoted = requests.utils.quote(name, safe="")
        props = "Title,IUPACName,MolecularFormula,CanonicalSMILES,IsomericSMILES,InChI,InChIKey"
        url = f"{PUBCHEM_BASE}/compound/name/{quoted}/property/{props}/JSON"
        payload = self._get_json(url)
        row = None
        if payload:
            rows = payload.get("PropertyTable", {}).get("Properties", [])
            row = rows[0] if rows else None
        self.property_cache[key] = row
        return row

    def get_synonyms(self, cid: int, limit: int = 50) -> List[str]:
        if cid in self.synonym_cache:
            return self.synonym_cache[cid]
        url = f"{PUBCHEM_BASE}/compound/cid/{cid}/synonyms/JSON"
        payload = self._get_json(url)
        synonyms: List[str] = []
        if payload:
            info_list = payload.get("InformationList", {}).get("Information", [])
            if info_list:
                synonyms = info_list[0].get("Synonym", [])[:limit]
        self.synonym_cache[cid] = synonyms
        return synonyms


# -----------------------------------------------------------------------------
# Resolution and categorization
# -----------------------------------------------------------------------------
@dataclass
class Resolution:
    input_compound_name: str
    query_name_normalized: str
    pubchem_cid: Optional[int] = None
    pubchem_title: Optional[str] = None
    iupac_name: Optional[str] = None
    molecular_formula: Optional[str] = None
    canonical_smiles: Optional[str] = None
    isomeric_smiles: Optional[str] = None
    inchi: Optional[str] = None
    inchikey: Optional[str] = None
    synonym_sample: Optional[str] = None
    structure_category: str = "other"
    structure_reason: Optional[str] = None
    aroma_primary: str = "neutral"
    aroma_secondary: str = "unclear"
    aroma_tags: str = "neutral"
    match_confidence: str = "unresolved"
    resolution_status: str = "unresolved"


def normalize_text(s: object) -> str:
    if s is None:
        return ""
    s = str(s)
    s = unicodedata.normalize("NFKC", s)
    s = s.translate(PUNCT_TRANSLATION)
    for k, v in GREEK_MAP.items():
        s = s.replace(k, v)
        s = s.replace(k.upper(), v)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def normalize_query_name(name: str) -> str:
    s = normalize_text(name)
    s = s.replace("[", " ").replace("]", " ")
    s = s.replace("{", " ").replace("}", " ")
    s = re.sub(r"\(unkn\.str\.\)", "", s, flags=re.I)
    s = re.sub(r"\s+,", ",", s)
    s = re.sub(r",\s+", ",", s)
    s = re.sub(r"\s*-\s*", "-", s)
    # helpful search alternations: alpha-pinene should be PubChem-friendly.
    s = s.strip(" ,;:")
    return s


def candidate_query_names(name: str) -> List[str]:
    base = normalize_query_name(name)
    cands = [base]

    replacements = [
        (r"\balpha-", "alpha "),
        (r"\bbeta-", "beta "),
        (r"\bgamma-", "gamma "),
        (r"\bdelta-", "delta "),
        (r"\balpha\s+", "alpha-"),
        (r"\bbeta\s+", "beta-"),
        (r"\bgamma\s+", "gamma-"),
        (r"\bdelta\s+", "delta-"),
    ]
    for pat, repl in replacements:
        alt = re.sub(pat, repl, base, flags=re.I)
        if alt not in cands:
            cands.append(alt)

    # drop leading stereochemical descriptors as a fallback
    stripped = re.sub(r"^\((?:[ERSZ]|cis|trans|\d+[ERSZ,]*)\)-", "", base, flags=re.I)
    if stripped and stripped not in cands:
        cands.append(stripped)

    return [c for c in cands if c]


def safe_text(v: object) -> Optional[str]:
    if v is None:
        return None
    if isinstance(v, float) and math.isnan(v):
        return None
    s = str(v).strip()
    return s or None


def choose_best_resolution(compound_name: str, client: PubChemClient) -> Resolution:
    norm = normalize_query_name(compound_name)
    low = norm.casefold()

    # Manual override if the exact normalized name is in the dictionary.
    if low in MOLECULE_OVERRIDE:
        override = MOLECULE_OVERRIDE[low]
    else:
        override = None

    best_props = None
    best_cid = None
    best_score = -1
    best_confidence = "unresolved"
    best_status = "not_found"
    best_synonyms: List[str] = []

    tried: List[str] = []
    for cand in candidate_query_names(compound_name):
        tried.append(cand)
        # First, try property-by-name directly.
        props = client.get_properties_by_name(cand)
        if props:
            cid = props.get("CID")
            score = score_candidate(norm, props, [])
            if score > best_score:
                best_score = score
                best_props = props
                best_cid = cid
                best_confidence = "high" if score >= 100 else "medium"
                best_status = "resolved_by_name_property"

        # Also retrieve explicit CID candidates when needed.
        cids = client.search_cids(cand)
        for cid in cids[:5]:
            props2 = client.get_properties_by_cid(cid)
            if not props2:
                continue
            synonyms = client.get_synonyms(cid, limit=30)
            score = score_candidate(norm, props2, synonyms)
            if score > best_score:
                best_score = score
                best_props = props2
                best_cid = cid
                best_synonyms = synonyms
                best_confidence = "high" if score >= 120 else ("medium" if score >= 80 else "low")
                best_status = "resolved_by_cid_search"

    if best_props is None:
        res = Resolution(
            input_compound_name=compound_name,
            query_name_normalized=norm,
            match_confidence="unresolved",
            resolution_status="not_found",
        )
        apply_structure_and_aroma(res, override)
        return res

    res = Resolution(
        input_compound_name=compound_name,
        query_name_normalized=norm,
        pubchem_cid=int(best_cid) if best_cid is not None else None,
        pubchem_title=safe_text(best_props.get("Title")),
        iupac_name=safe_text(best_props.get("IUPACName")),
        molecular_formula=safe_text(best_props.get("MolecularFormula")),
        canonical_smiles=safe_text(best_props.get("CanonicalSMILES")),
        isomeric_smiles=safe_text(best_props.get("IsomericSMILES")),
        inchi=safe_text(best_props.get("InChI")),
        inchikey=safe_text(best_props.get("InChIKey")),
        synonym_sample=" | ".join(best_synonyms[:8]) if best_synonyms else None,
        match_confidence=best_confidence,
        resolution_status=best_status,
    )
    apply_structure_and_aroma(res, override)
    return res


def score_candidate(query_name: str, props: dict, synonyms: List[str]) -> int:
    q = query_name.casefold()
    score = 0
    title = normalize_query_name(props.get("Title", "")).casefold()
    iupac = normalize_query_name(props.get("IUPACName", "")).casefold()
    syns = [normalize_query_name(s).casefold() for s in synonyms]

    if title == q:
        score += 120
    elif title.replace("-", " ") == q.replace("-", " "):
        score += 105
    elif q in title or title in q:
        score += 70

    if iupac == q:
        score += 90
    elif iupac.replace("-", " ") == q.replace("-", " "):
        score += 75
    elif q and (q in iupac or iupac in q):
        score += 50

    for syn in syns[:20]:
        if syn == q:
            score += 110
            break
        if syn.replace("-", " ") == q.replace("-", " "):
            score += 95
            break
        if q and (q in syn or syn in q):
            score += 45
            break

    # Strong hints if distinctive tokens line up.
    tokens = [t for t in re.split(r"[^a-z0-9]+", q) if t]
    combined = " ".join([title, iupac] + syns[:10])
    hit_tokens = sum(1 for t in tokens if len(t) > 2 and t in combined)
    score += min(hit_tokens * 8, 40)
    return score


def apply_structure_and_aroma(res: Resolution, override: Optional[dict]) -> None:
    category, reason = infer_structure_category(
        original_name=res.input_compound_name,
        normalized_name=res.query_name_normalized,
        title=res.pubchem_title,
        iupac=res.iupac_name,
        smiles=res.isomeric_smiles or res.canonical_smiles,
    )

    if override:
        category = override.get("structure_category", category)
        reason = override.get("structure_reason", reason)

    aroma = STRUCTURE_TO_AROMA.get(category, STRUCTURE_TO_AROMA["other"])
    primary = aroma["primary"]
    secondary = aroma["secondary"]
    tags = aroma["tags"]

    if override:
        primary = override.get("aroma_primary", primary)
        secondary = override.get("aroma_secondary", secondary)
        tags = override.get("aroma_tags", tags)

    res.structure_category = category
    res.structure_reason = reason
    res.aroma_primary = primary
    res.aroma_secondary = secondary
    res.aroma_tags = " | ".join(tags if isinstance(tags, list) else [str(tags)])


def infer_structure_category(
    original_name: Optional[str],
    normalized_name: Optional[str],
    title: Optional[str],
    iupac: Optional[str],
    smiles: Optional[str],
) -> Tuple[str, str]:
    texts = [normalize_query_name(x or "").casefold() for x in [original_name, normalized_name, title, iupac] if x]
    combined = " | ".join(texts)

    for category, patterns in NAME_PATTERNS:
        for pat in patterns:
            if re.search(pat, combined, flags=re.I):
                return category, f"matched name/IUPAC pattern: {pat}"

    smiles_s = smiles or ""
    for category, hints in SMILES_HINTS:
        for hint in hints:
            if hint in smiles_s:
                return category, f"matched SMILES hint: {hint}"

    # Additional generic SMILES logic.
    if smiles_s:
        if re.search(r"C\(=O\)O", smiles_s):
            # Avoid overriding clearer lactone name-based matches above.
            return "ester", "SMILES contains carbonyl-oxygen ester motif C(=O)O"
        if re.search(r"C=O", smiles_s):
            # If aldehyde-style terminal pattern appears, favor aldehyde.
            if re.search(r"C=O$|\[CH\]=O|C\(=O\)H", smiles_s):
                return "aldehyde", "SMILES suggests aldehydic carbonyl"
            return "ketone", "SMILES contains generic carbonyl motif"
        if "O" in smiles_s:
            return "alcohol", "fallback: oxygen-containing compound without stronger structural cue"
        if re.fullmatch(r"[C0-9@+\-\[\]\(\)=#/\\]+", smiles_s):
            return "hydrocarbon", "fallback: hydrocarbon-like SMILES without heteroatom cue"

    return "other", "no reliable structure cue found"


# -----------------------------------------------------------------------------
# Main build logic
# -----------------------------------------------------------------------------
def build_tables(input_csv: str, output_dir: str) -> Tuple[str, str, str]:
    os.makedirs(output_dir, exist_ok=True)

    df = pd.read_csv(input_csv, encoding=ENCODING)
    if "compound_name" not in df.columns:
        raise ValueError("Input CSV must contain a 'compound_name' column.")

    unique_names = sorted(df["compound_name"].dropna().astype(str).unique().tolist())
    client = PubChemClient()

    resolution_rows: List[dict] = []
    for idx, name in enumerate(unique_names, start=1):
        try:
            res = choose_best_resolution(name, client)
        except Exception as exc:  # pragma: no cover - runtime/network branch
            res = Resolution(
                input_compound_name=name,
                query_name_normalized=normalize_query_name(name),
                resolution_status=f"error: {type(exc).__name__}",
                match_confidence="unresolved",
            )
            apply_structure_and_aroma(res, None)
        resolution_rows.append(asdict(res))
        if idx % 100 == 0:
            print(f"Resolved {idx}/{len(unique_names)} compounds...", file=sys.stderr)

    master_df = pd.DataFrame(resolution_rows).sort_values(["input_compound_name"]).reset_index(drop=True)

    enriched_df = df.merge(
        master_df,
        left_on="compound_name",
        right_on="input_compound_name",
        how="left",
    )

    # Reorder for easier downstream interpretation.
    front_cols = [
        "canonical",
        "compound_name",
        "ppm_mean",
        "ppm_min",
        "ppm_max",
        "mg_per_g",
        "matched_vcf_names",
        "vcf_product_names",
        "input_compound_name",
        "query_name_normalized",
        "pubchem_cid",
        "pubchem_title",
        "iupac_name",
        "molecular_formula",
        "canonical_smiles",
        "isomeric_smiles",
        "inchi",
        "inchikey",
        "structure_category",
        "structure_reason",
        "aroma_primary",
        "aroma_secondary",
        "aroma_tags",
        "match_confidence",
        "resolution_status",
        "synonym_sample",
    ]
    remaining = [c for c in enriched_df.columns if c not in front_cols]
    enriched_df = enriched_df[front_cols + remaining]

    # Add a light molecule-centric summary helpful for reverse tracing from model outputs.
    molecule_summary = (
        enriched_df.groupby(
            [
                "compound_name",
                "pubchem_cid",
                "pubchem_title",
                "iupac_name",
                "molecular_formula",
                "canonical_smiles",
                "isomeric_smiles",
                "inchi",
                "inchikey",
                "structure_category",
                "structure_reason",
                "aroma_primary",
                "aroma_secondary",
                "aroma_tags",
                "match_confidence",
                "resolution_status",
            ],
            dropna=False,
            as_index=False,
        )
        .agg(
            ingredient_count=("canonical", "nunique"),
            ingredient_names=("canonical", lambda s: " | ".join(sorted(pd.Series(s).dropna().astype(str).unique().tolist()))),
            total_ppm_mean=("ppm_mean", "sum"),
            max_ppm_mean=("ppm_mean", "max"),
            total_mg_per_g=("mg_per_g", "sum"),
            matched_vcf_names=("matched_vcf_names", lambda s: " | ".join(sorted({x for x in s.dropna().astype(str) if x}))),
            vcf_product_names=("vcf_product_names", lambda s: " | ".join(sorted({x for x in s.dropna().astype(str) if x}))),
        )
        .sort_values(["compound_name"]) 
        .reset_index(drop=True)
    )

    enriched_path = os.path.join(output_dir, "vcf_compounds_pubchem_structure_aroma_enriched.csv")
    master_path = os.path.join(output_dir, "vcf_compound_pubchem_structure_aroma_master.csv")
    summary_path = os.path.join(output_dir, "vcf_compound_molecule_summary.csv")

    enriched_df.to_csv(enriched_path, index=False, encoding=ENCODING)
    master_df.to_csv(master_path, index=False, encoding=ENCODING)
    molecule_summary.to_csv(summary_path, index=False, encoding=ENCODING)

    return enriched_path, master_path, summary_path


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Enrich VCF compound table with PubChem, structure category, and aroma labels.")
    parser.add_argument(
        "--input",
        default="../compound_scraping/vcf_ingred_compound_tables/vcf_ingredient_compounds_numeric_canonical_aggregated.csv",
        help="Input CSV path (default: uploaded aggregated CSV).",
    )
    parser.add_argument(
        "--output_dir",
        default=".",
        help="Output directory.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    enriched_path, master_path, summary_path = build_tables(args.input, args.output_dir)
    print("Done.")
    print(f"Enriched table : {enriched_path}")
    print(f"Master table   : {master_path}")
    print(f"Summary table  : {summary_path}")


if __name__ == "__main__":
    main()
