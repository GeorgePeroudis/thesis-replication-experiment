import re
import unicodedata
from difflib import SequenceMatcher

# Optional fast fuzzy backend; falls back to stdlib difflib.
try:
    from rapidfuzz.distance import Levenshtein as _RF_Lev
    def _lev_ratio(a, b):
        return _RF_Lev.normalized_similarity(a, b)
    _FUZZ_BACKEND = "rapidfuzz"
except Exception:
    def _lev_ratio(a, b):
        return SequenceMatcher(None, a, b).ratio()
    _FUZZ_BACKEND = "difflib"

import math

# --- class-level constant distances ---
CLS_EXACT = 0.0
CLS_SEMANTIC = 0.5      # matched class, different name
CLS_NONE = 1.0          # missing class / spurious class

# --- member & relationship vector dimensionality ---
# Number of feature dimensions in the comparison vector. A full FN/FP yields
# sqrt(MEMBER_DIMS) which must equal 2.0, so MEMBER_DIMS = 4.
MEMBER_DIMS = 4         # <name|type|visibility|static> -> sqrt(4)=2.0
REL_DIMS = 4            # relationship vector -> full miss = sqrt(4)=2.0

def vector_distance(n_errors, dims):
    """Euclidean norm of a comparison vector with `n_errors` mismatched
    dimensions out of `dims`. Full miss (n_errors==dims) -> sqrt(dims)."""
    n_errors = max(0, min(n_errors, dims))
    return math.sqrt(n_errors)

# Convenience constants for the common per-element outcomes.
MEMBER_ONE_ERROR = vector_distance(1, MEMBER_DIMS)   # 1.0
MEMBER_TWO_ERRORS = vector_distance(2, MEMBER_DIMS)  # 1.414
MEMBER_NONE = vector_distance(MEMBER_DIMS, MEMBER_DIMS)   # 2.0 (FN/FP)
REL_TYPE_MISMATCH = vector_distance(1, REL_DIMS)     # 1.0 (one wrong dim: type)
REL_NONE = vector_distance(REL_DIMS, REL_DIMS)       # 2.0 (FN/FP)


def _as_member_dict(m):
    """Accept a member as a bare string (gold standard: name only, methods
    end with '()') or as a structured dict (parser output). Return a uniform
    dict with name/type/visibility/static."""
    if isinstance(m, dict):
        return {"name": m.get("name", ""),
                "type": m.get("type") or m.get("return_type"),
                "visibility": m.get("visibility", "unspecified"),
                "static": bool(m.get("static", False))}
    s = str(m).strip()
    if s.endswith("()"):
        s = s[:-2].strip()
    return {"name": s, "type": None, "visibility": "unspecified",
            "static": False}


def member_vector_distance(gold_m, gen_m, name_level):
    """
    Euclidean distance over the comparison vector <name|type|visibility|static>,
    comparing ONLY the dimensions the gold standard actually specifies
    (adaptive n). `name_level` is the cascade level at which the NAMES matched
    (1=exact, 2/3=soft) so a soft name match contributes a name-dimension error
    consistent with the De Bari scheme.
    Returns the per-element distance sqrt(sum(e_i^2)).
    """
    g = _as_member_dict(gold_m)
    e = _as_member_dict(gen_m)
    errors = []

    # name dimension: 0 if exact (L1), 1 if only soft-matched (L2/L3)
    errors.append(0 if name_level == 1 else 1)

    # type dimension — only if gold specifies a type
    if g["type"] is not None:
        errors.append(0 if (e["type"] is not None
                            and normalize(e["type"]) == normalize(g["type"]))
                      else 1)
    # visibility dimension — only if gold specifies visibility
    if g["visibility"] != "unspecified":
        errors.append(0 if e["visibility"] == g["visibility"] else 1)
    # static dimension — only if gold marks it static (asymmetric: gold rarely
    # specifies, so compare only when it does)
    if g["static"]:
        errors.append(0 if e["static"] else 1)

    return math.sqrt(sum(x * x for x in errors))


def member_full_miss_distance(gold_m):
    """Distance for a missing/spurious member: all specified dimensions = 1.
    Gold-only members define the dimensionality; a bare-name gold => sqrt(1)?
    No — per De Bari a full miss maximises the vector, so we use the full
    MEMBER_DIMS to keep FN/FP at 2.0, matching the observed sheet values."""
    return MEMBER_NONE

# Thresholds.
LEXICAL_THRESHOLD = 0.85     # L2 (tune; report value used)
SEMANTIC_THRESHOLD = 0.80    # L3, per Ramachandran et al.

def align_members(gold_members, gen_members, embedder=None, strict=False):
    """
    Align attributes or methods. Matching is done on the NAME (via the cascade),
    but the per-element DISTANCE uses the adaptive comparison vector
    <name|type|visibility|static> over dimensions the gold specifies (§3.5.4).
    Accepts members as bare strings (gold) or structured dicts (parser output).
    """
    def name_of(m):
        return m["name"] if isinstance(m, dict) else (
            str(m)[:-2].strip() if str(m).strip().endswith("()") else str(m).strip())

    gold = list(gold_members)
    gen = list(gen_members)
    used, matched = set(), set()
    tp = []

    candidates = []
    for gi, g in enumerate(gold):
        for ei, e in enumerate(gen):
            lvl, score = match_level(name_of(g), name_of(e), embedder)
            if lvl == 0:
                continue
            if strict and lvl != 1:
                continue
            candidates.append((lvl, -score, gi, ei, g, e))
    candidates.sort(key=lambda c: (c[0], c[1]))

    for lvl, negscore, gi, ei, g, e in candidates:
        if gi in matched or ei in used:
            continue
        matched.add(gi)
        used.add(ei)
        dist = member_vector_distance(g, e, lvl)
        tp.append({"gold": name_of(g), "gen": name_of(e), "level": lvl,
                   "distance": dist})

    fn = [g for i, g in enumerate(gold) if i not in matched]
    fp = [e for i, e in enumerate(gen) if i not in used]
    components = [m["distance"] for m in tp]
    components += [MEMBER_NONE] * (len(fn) + len(fp))
    distance = math.sqrt(sum(c * c for c in components))
    return {"tp": tp, "fp": fp, "fn": fn,
            "n_tp": len(tp), "n_fp": len(fp), "n_fn": len(fn),
            "distance": distance, "components": components}


# Minimal plural/lemmatization without NLTK (keeps zero-dependency core).
def _singularize(token: str) -> str:
    if len(token) > 3 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("ses"):
        return token[:-2]
    if len(token) > 2 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def normalize(name: str) -> str:
    """Level 0: lowercase, split camelCase/snake_case, singularize tokens."""
    if not name:
        return ""
    s = unicodedata.normalize("NFKD", name)
    s = s.strip().strip('"').strip()
    # split camelCase / PascalCase
    s = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", s)
    s = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", " ", s)
    # separators -> space
    s = re.sub(r"[_\-./]+", " ", s)
    s = re.sub(r"[^\w\s]", " ", s)
    s = s.lower()
    tokens = [_singularize(t) for t in s.split()]
    return " ".join(tokens).strip()


def match_level(a: str, b: str, embedder=None,
                lexical_thr=LEXICAL_THRESHOLD,
                semantic_thr=SEMANTIC_THRESHOLD):
    """Return (level, score). level in {1,2,3,0}; 0 means no match."""
    na, nb = normalize(a), normalize(b)
    if na and na == nb:
        return 1, 1.0

    # L2a: token-subset / strong token overlap (e.g. "manager" vs
    # "project manager"). Deterministic, catches head-noun containment that
    # raw edit distance misses.
    ta, tb = set(na.split()), set(nb.split())
    if ta and tb:
        if ta <= tb or tb <= ta:
            return 2, 0.9
        jacc = len(ta & tb) / len(ta | tb)
        if jacc >= 0.5:
            return 2, 0.5 + 0.5 * jacc

    # L2b: lexical edit-distance ratio.
    lex = _lev_ratio(na, nb)
    if lex >= lexical_thr:
        return 2, lex

    if embedder is not None:
        sem = embedder(na, nb)
        if sem >= semantic_thr:
            return 3, sem
    return 0, lex


def _match_distance(level, kind):
    """Per-element distance for a matched pair, by element kind and the level
    at which it matched.
      kind='class':  L1->0.0, L2/L3->0.5 (semantic, different name)
      kind='member': L1->0.0, L2/L3->1.0 (one dimension: name) [vector norm]
    """
    if level == 1:
        return 0.0
    if kind == "class":
        return CLS_SEMANTIC          # 0.5
    return MEMBER_ONE_ERROR          # 1.0 (name dimension differs)


def align_sets(gold_items, gen_items, embedder=None, strict=False,
               kind="member"):
    """
    Greedy one-to-one alignment between two lists of names.
    `kind` selects the De Bari distance scheme:
      'class'  -> constant distances (0 / 0.5 / 1.0-miss)
      'member' -> comparison-vector Euclidean (0 / 1 / ... / 2.0-miss)

    strict=True  -> only L1 counts as a true positive (L2/L3 -> unmatched).
    strict=False -> L1/L2/L3 all count as true positives (soft).
    """
    gold = list(gold_items)
    gen = list(gen_items)
    used_gen = set()
    tp = []
    matched_gold = set()

    candidates = []
    for gi, g in enumerate(gold):
        for ei, e in enumerate(gen):
            lvl, score = match_level(g, e, embedder)
            if lvl == 0:
                continue
            if strict and lvl != 1:
                continue
            candidates.append((lvl, -score, gi, ei, g, e))
    candidates.sort(key=lambda c: (c[0], c[1]))

    for lvl, negscore, gi, ei, g, e in candidates:
        if gi in matched_gold or ei in used_gen:
            continue
        matched_gold.add(gi)
        used_gen.add(ei)
        tp.append({"gold": g, "gen": e, "level": lvl, "score": -negscore,
                   "distance": _match_distance(lvl, kind)})

    fn = [g for i, g in enumerate(gold) if i not in matched_gold]   # missing
    fp = [e for i, e in enumerate(gen) if i not in used_gen]        # spurious

    # Per-element distance components; combined as Euclidean norm (De Bari).
    components = [m["distance"] for m in tp]
    miss_distance = CLS_NONE if kind == "class" else MEMBER_NONE
    components += [miss_distance] * (len(fn) + len(fp))
    distance = math.sqrt(sum(c * c for c in components))

    return {"tp": tp, "fp": fp, "fn": fn,
            "n_tp": len(tp), "n_fp": len(fp), "n_fn": len(fn),
            "distance": distance, "components": components}


def prf(n_tp, n_fp, n_fn):
    precision = n_tp / (n_tp + n_fp) if (n_tp + n_fp) else 0.0
    recall = n_tp / (n_tp + n_fn) if (n_tp + n_fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) else 0.0)
    return {"precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4)}
    precision = n_tp / (n_tp + n_fp) if (n_tp + n_fp) else 0.0
    recall = n_tp / (n_tp + n_fn) if (n_tp + n_fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) else 0.0)
    return {"precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4)}


def align_relationships(gold_rels, gen_rels, embedder=None, strict=False):
    """
    Align relationship lists.
      Strict: endpoints align (in either order) AND type matches.
      Soft:   a connection between the two endpoints exists (any type/dir).
    gold_rels / gen_rels are dicts with keys: type, source, target.
    """
    def endpoints_align(g, e):
        gs, gt = g["source"], g["target"]
        es, et = e["source"], e["target"]
        same = (match_level(gs, es, embedder)[0] and
                match_level(gt, et, embedder)[0])
        swap = (match_level(gs, et, embedder)[0] and
                match_level(gt, es, embedder)[0])
        return same or swap

    gold = list(gold_rels)
    gen = list(gen_rels)
    used, matched = set(), set()
    tp, distance = [], 0.0

    candidates = []
    for gi, g in enumerate(gold):
        for ei, e in enumerate(gen):
            if not endpoints_align(g, e):
                continue
            type_ok = (g["type"] == e["type"])
            if strict and not type_ok:
                continue
            lvl = 1 if type_ok else 2
            candidates.append((lvl, gi, ei, g, e, type_ok))

    candidates.sort(key=lambda c: c[0])
    for lvl, gi, ei, g, e, type_ok in candidates:
        if gi in matched or ei in used:
            continue
        matched.add(gi)
        used.add(ei)
        dist = 0.0 if type_ok else REL_TYPE_MISMATCH
        tp.append({
            "gold": g.get("raw", f'{g["type"]}({g["source"]},{g["target"]})'),
            "gen": e.get("raw", f'{e["type"]}({e["source"]},{e["target"]})'),
            "level": lvl, "type_match": type_ok, "distance": dist})

    fn = [g for i, g in enumerate(gold) if i not in matched]
    fp = [e for i, e in enumerate(gen) if i not in used]
    components = [m["distance"] for m in tp]
    components += [REL_NONE] * (len(fn) + len(fp))
    distance = math.sqrt(sum(c * c for c in components))
    return {"tp": tp, "fp": fp, "fn": fn,
            "n_tp": len(tp), "n_fp": len(fp), "n_fn": len(fn),
            "distance": distance, "components": components}


def load_embedder(model_name="all-MiniLM-L6-v2"):
    """
    Returns a callable embedder(a, b) -> cosine similarity in [0,1], or None
    if sentence-transformers / the model are unavailable (offline).
    Run only where the model is downloaded/cached.
    """
    try:
        from sentence_transformers import SentenceTransformer, util
        model = SentenceTransformer(model_name)

        def _emb(a, b):
            ea, eb = model.encode([a, b], convert_to_tensor=True,
                                  normalize_embeddings=True)
            return float(util.cos_sim(ea, eb))
        return _emb
    except Exception as e:
        print(f"[matching] embeddings unavailable ({e}); using L0-L2 only.")
        return None


if __name__ == "__main__":
    print("fuzzy backend:", _FUZZ_BACKEND)
    pairs = [
        ("Manager", "ProjectManager"),
        ("Manager", "Project Manager"),
        ("startDate", "start_date"),
        ("Start Date", "startDate"),
        ("Users", "User"),
        ("name", "projectID"),
        ("Teacher", "Faculty"),
    ]
    for a, b in pairs:
        lvl, sc = match_level(a, b)
        print(f"  {a:14} ~ {b:16} norm=({normalize(a)!r},{normalize(b)!r}) "
              f"level={lvl} score={sc:.3f}")