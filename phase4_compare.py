import argparse
import csv
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from uml_parser import parse_plantuml
from matching import (align_sets, align_relationships, align_members, prf,
                      load_embedder, LEXICAL_THRESHOLD, SEMANTIC_THRESHOLD,
                      _FUZZ_BACKEND, MEMBER_NONE)


def gold_to_rels(gold_rels):
    """gold uses endpoints[2]; normalize to source/target/type."""
    out = []
    for r in gold_rels:
        ep = r.get("endpoints") or [r.get("source"), r.get("target")]
        out.append({"type": r["type"], "source": ep[0], "target": ep[1],
                    "raw": r.get("raw", "")})
    return out


def flatten_members(classes, kind):
    """Collect all attributes/methods as 'Class::member' tokens for a global
    members comparison, plus a per-class dict for per-class comparison."""
    flat = []
    for cname, c in classes.items():
        for m in c.get(kind, []):
            flat.append(f"{cname}::{m}")
    return flat


def compare_members_per_class(gold_classes, gen_classes, class_alignment,
                              kind, embedder, strict):
    """
    Compare attributes (or methods) WITHIN aligned class pairs only, so a
    correct attribute under the wrong class isn't spuriously credited.
    class_alignment: list of (gold_name, gen_name) matched class pairs.
    Returns aggregated tp/fp/fn and distance components.
    """
    n_tp = n_fp = n_fn = 0
    components = []
    for gname, ename in class_alignment:
        g_members = gold_classes.get(gname, {}).get(kind, [])
        e_members = gen_classes.get(ename, {}).get(kind, [])
        res = align_members(g_members, e_members, embedder=embedder,
                            strict=strict)
        n_tp += res["n_tp"]; n_fp += res["n_fp"]; n_fn += res["n_fn"]
        components += res["components"]
    # members under gold classes that were never matched at all => all FN
    matched_gold = {g for g, _ in class_alignment}
    for gname, c in gold_classes.items():
        if gname not in matched_gold:
            miss = len(c.get(kind, []))
            n_fn += miss
            components += [MEMBER_NONE] * miss
    # members under spurious (hallucinated) gen classes => all FP
    matched_gen = {e for _, e in class_alignment}
    for ename, c in gen_classes.items():
        if ename not in matched_gen:
            extra = len(c.get(kind, []))
            n_fp += extra
            components += [MEMBER_NONE] * extra
    distance = math.sqrt(sum(d * d for d in components))
    return {"n_tp": n_tp, "n_fp": n_fp, "n_fn": n_fn,
            "distance": distance, "components": components}


def evaluate_run(rec, gold, embedder):
    """Return a flat dict of all metrics for one run (both strict & soft)."""
    parsed = parse_plantuml(rec.get("plantuml") or "")
    gen_classes = parsed["classes"]
    gen_rels = parsed["relationships"]

    gold_classes = gold["classes"]
    gold_rels = gold_to_rels(gold["relationships"])

    row = {
        "exercise_id": rec["exercise_id"],
        "difficulty": rec.get("difficulty"),
        "model": rec["model"],
        "strategy": rec["strategy"],
        "n_gold_classes": len(gold_classes),
        "n_gen_classes": len(gen_classes),
    }

    all_components_by_regime = {"strict": [], "soft": []}

    for regime, strict in (("strict", True), ("soft", False)):
        # ---- classes ----
        cls = align_sets(list(gold_classes.keys()),
                         list(gen_classes.keys()),
                         embedder=embedder, strict=strict, kind="class")
        cls_prf = prf(cls["n_tp"], cls["n_fp"], cls["n_fn"])

        # class alignment pairs (gold_name, gen_name) for member comparison
        alignment = [(m["gold"], m["gen"]) for m in cls["tp"]]

        # ---- attributes & methods (within aligned classes) ----
        att = compare_members_per_class(gold_classes, gen_classes, alignment,
                                        "attributes", embedder, strict)
        met = compare_members_per_class(gold_classes, gen_classes, alignment,
                                        "methods", embedder, strict)
        att_prf = prf(att["n_tp"], att["n_fp"], att["n_fn"])
        met_prf = prf(met["n_tp"], met["n_fp"], met["n_fn"])

        # ---- relationships ----
        rel = align_relationships(gold_rels, gen_rels,
                                  embedder=embedder, strict=strict)
        rel_prf = prf(rel["n_tp"], rel["n_fp"], rel["n_fn"])

        # ---- overall (micro-averaged across categories) ----
        tp = cls["n_tp"] + att["n_tp"] + met["n_tp"] + rel["n_tp"]
        fp = cls["n_fp"] + att["n_fp"] + met["n_fp"] + rel["n_fp"]
        fn = cls["n_fn"] + att["n_fn"] + met["n_fn"] + rel["n_fn"]
        overall_prf = prf(tp, fp, fn)

        comps = (cls["components"] + att["components"]
                 + met["components"] + rel["components"])
        all_components_by_regime[regime] = comps
        total_distance = math.sqrt(sum(d * d for d in comps))

        p = regime  # column prefix
        row.update({
            f"{p}_classes_P": cls_prf["precision"], f"{p}_classes_R": cls_prf["recall"], f"{p}_classes_F1": cls_prf["f1"],
            f"{p}_attributes_P": att_prf["precision"], f"{p}_attributes_R": att_prf["recall"], f"{p}_attributes_F1": att_prf["f1"],
            f"{p}_methods_P": met_prf["precision"], f"{p}_methods_R": met_prf["recall"], f"{p}_methods_F1": met_prf["f1"],
            f"{p}_relationships_P": rel_prf["precision"], f"{p}_relationships_R": rel_prf["recall"], f"{p}_relationships_F1": rel_prf["f1"],
            f"{p}_overall_P": overall_prf["precision"], f"{p}_overall_R": overall_prf["recall"], f"{p}_overall_F1": overall_prf["f1"],
            f"{p}_overall_TP": tp, f"{p}_overall_FP": fp, f"{p}_overall_FN": fn,
            f"{p}_distance_total": round(total_distance, 4),
        })

    # ---- hallucination metrics (computed on the SOFT alignment) ----
    # Overgeneration = spurious elements / produced elements (soft FP rate)
    soft_tp = row["soft_overall_TP"]; soft_fp = row["soft_overall_FP"]
    produced = soft_tp + soft_fp
    row["overgeneration_rate"] = round(soft_fp / produced, 4) if produced else 0.0

    # Misclassification = relationships whose endpoints align but type wrong.
    # Re-run a soft relationship alignment and count type mismatches among TPs.
    rel_soft = align_relationships(gold_rels, gen_rels, embedder=embedder, strict=False)
    aligned = rel_soft["n_tp"]
    misclassified = sum(1 for m in rel_soft["tp"] if not m.get("type_match", True))
    row["n_relationships_aligned"] = aligned
    row["n_relationships_misclassified"] = misclassified
    row["misclassification_rate"] = round(misclassified / aligned, 4) if aligned else 0.0

    # ---- Completeness Ratio: recovered gold elements / total gold elements ----
    total_gold = (len(gold_classes)
                  + sum(len(c["attributes"]) for c in gold_classes.values())
                  + sum(len(c["methods"]) for c in gold_classes.values())
                  + len(gold_rels))
    recovered = row["soft_overall_TP"]
    row["completeness_ratio"] = round(recovered / total_gold, 4) if total_gold else 0.0

    # ---- Constraint Satisfaction ----
    # Constraints we can check automatically from the generated diagram:
    #   - multiplicities present on relationships that should carry them
    #   - visibility markers present on members
    # CS = satisfied / total constraints the diagram attempts.
    satisfied = total_constraints = 0
    # visibility markers on generated members
    for c in gen_classes.values():
        for m in c.get("attributes", []) + c.get("methods", []):
            total_constraints += 1
            if isinstance(m, dict) and m.get("visibility", "unspecified") != "unspecified":
                satisfied += 1
    # multiplicities on generated relationships (parsed raw contains quotes)
    for r in gen_rels:
        raw = r.get("raw", "")
        total_constraints += 1
        if '"' in raw:          # a multiplicity like "1", "*", "0..1"
            satisfied += 1
    row["constraint_satisfaction"] = (round(satisfied / total_constraints, 4)
                                      if total_constraints else 0.0)
    row["n_constraints_total"] = total_constraints
    row["n_constraints_satisfied"] = satisfied

    # ---- Method Quantity & Signature Richness (§3.5.2) ----
    gen_methods = [m for c in gen_classes.values() for m in c.get("methods", [])]
    row["method_quantity"] = len(gen_methods)
    # Signature richness: average count of present signature features per method
    # (visibility specified, has params, has return type, static flag set).
    if gen_methods:
        rich = 0
        for m in gen_methods:
            if not isinstance(m, dict):
                continue
            feats = 0
            if m.get("visibility", "unspecified") != "unspecified":
                feats += 1
            if m.get("params"):
                feats += 1
            if m.get("return_type"):
                feats += 1
            if m.get("static"):
                feats += 1
            rich += feats
        row["signature_richness"] = round(rich / len(gen_methods), 4)
        # also expose total parameter count as a coarse richness proxy
        row["total_parameters"] = sum(len(m.get("params", []))
                                      for m in gen_methods if isinstance(m, dict))
    else:
        row["signature_richness"] = 0.0
        row["total_parameters"] = 0

    # provenance for reproducibility
    row["n_unparsed_lines"] = len(parsed["unparsed_lines"])
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compiled", default="compiled.jsonl")
    ap.add_argument("--dataset", default="dataset.json")
    ap.add_argument("--out", default="metrics.csv")
    ap.add_argument("--alignments-out", default="alignments.jsonl",
                    help="per-run alignment detail for manual validation")
    ap.add_argument("--embeddings", choices=["on", "off"], default="on")
    ap.add_argument("--include-uncompiled", action="store_true",
                    help="also score runs that failed compilation (default: "
                         "skip them, as their syntax already failed)")
    args = ap.parse_args()

    # ---- embeddings: load and HARD-ASSERT if requested ----
    if args.embeddings == "on":
        embedder = load_embedder("all-MiniLM-L6-v2")
        assert embedder is not None, (
            "Embeddings requested (--embeddings on) but the model failed to "
            "load. Install sentence-transformers and pre-download the model, "
            "or run with --embeddings off (L0-L2 only, for testing).")
        print(f"Soft matching: L0-L3 (embeddings ON, threshold={SEMANTIC_THRESHOLD})")
    else:
        embedder = None
        print("Soft matching: L0-L2 only (embeddings OFF) — testing mode")
    print(f"Fuzzy backend: {_FUZZ_BACKEND}, lexical_threshold={LEXICAL_THRESHOLD}")

    # ---- load gold standards ----
    with open(args.dataset, encoding="utf-8") as f:
        dataset = {ex["id"]: ex for ex in json.load(f)}

    # ---- iterate compiled runs ----
    rows = []
    align_f = open(args.alignments_out, "w", encoding="utf-8")
    n_skipped = 0
    with open(args.compiled, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if not args.include_uncompiled and rec.get("compiles") is not True:
                n_skipped += 1
                continue
            ex = dataset.get(rec["exercise_id"])
            if ex is None:
                print(f"  WARN: {rec['exercise_id']} not in dataset; skipping")
                continue
            row = evaluate_run(rec, ex["gold_standard"], embedder)
            rows.append(row)
            align_f.write(json.dumps({
                "exercise_id": rec["exercise_id"],
                "model": rec["model"], "strategy": rec["strategy"],
                "soft_F1": row["soft_overall_F1"],
                "strict_F1": row["strict_overall_F1"],
                "distance": row["soft_distance_total"],
            }, ensure_ascii=False) + "\n")
            print(f"  {rec['exercise_id']}/{rec['model']}/{rec['strategy']}: "
                  f"strictF1={row['strict_overall_F1']} "
                  f"softF1={row['soft_overall_F1']} "
                  f"dist={row['soft_distance_total']} "
                  f"overgen={row['overgeneration_rate']} "
                  f"misclass={row['misclassification_rate']}")
    align_f.close()

    if not rows:
        sys.exit("No rows produced. Did Phase 3 mark any run as compiles=true? "
                 "Use --include-uncompiled to score all runs.")

    # ---- write metrics.csv ----
    fieldnames = list(rows[0].keys())
    # union of keys in case textual metrics appear on some rows only
    for r in rows:
        for k in r:
            if k not in fieldnames:
                fieldnames.append(k)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print(f"\nWrote {len(rows)} rows to {args.out} "
          f"(skipped {n_skipped} uncompiled).")
    print(f"Alignment summary -> {args.alignments_out}")


if __name__ == "__main__":
    main()