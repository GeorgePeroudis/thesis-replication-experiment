import argparse
import glob
import json
import os
import subprocess
import sys
import tempfile
import time

from uml_parser import parse_plantuml


def preflight(plantuml_code):
    """
    Deterministic OFFLINE structural checks, run before (or instead of) the
    real compiler. Catches the obvious syntactic failures for free and lets
    us avoid spending compiler calls on hopeless inputs. Returns dict with
    ok (bool) and a list of issues. A fatal issue => syntactic fail already.
    """
    issues = []
    if not plantuml_code or not plantuml_code.strip():
        return {"ok": False, "issues": ["empty"]}
    if not __import__("re").search(r"@startuml", plantuml_code, 2):
        issues.append("missing_@startuml")
    if not __import__("re").search(r"@enduml", plantuml_code, 2):
        issues.append("missing_@enduml")
    if plantuml_code.count("{") != plantuml_code.count("}"):
        issues.append("unbalanced_braces")
    parsed = parse_plantuml(plantuml_code)
    if parsed["n_classes"] == 0:
        issues.append("no_classes")
    fatal = {"empty", "missing_@startuml", "missing_@enduml",
             "unbalanced_braces", "no_classes"}
    return {"ok": not any(i in fatal for i in issues), "issues": issues}


def compile_check(plantuml_code, jar_path, timeout=30, java_exe="java"):
    """
    Run official PlantUML in -syntax mode. Returns dict:
      {ok: bool, exit_code, error_text, error_type}
    -syntax reads from stdin and validates without rendering an image.
    """
    if not plantuml_code or "@startuml" not in plantuml_code:
        return {"ok": False, "exit_code": None,
                "error_text": "no @startuml block", "error_type": "no_diagram"}

    try:
        proc = subprocess.run(
            [java_exe, "-jar", jar_path, "-syntax"],
            input=plantuml_code, capture_output=True, text=True,
            timeout=timeout,
        )
    except FileNotFoundError:
        sys.exit(f"ERROR: java not found at '{java_exe}'. "
                 f"Pass --java with the full path to java.exe.")
    except subprocess.TimeoutExpired:
        return {"ok": False, "exit_code": None,
                "error_text": "compiler timeout", "error_type": "timeout"}

    out = (proc.stdout or "") + (proc.stderr or "")
    # In -syntax mode PlantUML prints "(error)" and details on failure;
    # a clean diagram prints "(...)" / nothing with exit code 0.
    failed = (proc.returncode != 0) or ("ERROR" in out) or ("(error)" in out.lower())
    if failed:
        return {"ok": False, "exit_code": proc.returncode,
                "error_text": out.strip()[:500],
                "error_type": _classify_error(out)}
    return {"ok": True, "exit_code": proc.returncode,
            "error_text": None, "error_type": None}


def verify_toolchain(java_exe, jar_path):
    """
    Fail fast with a clear message if Java/jar are misconfigured, instead of
    writing N false 'compile failed' records. Catches wrong path, wrong Java
    version (UnsupportedClassVersionError), etc.
    """
    try:
        proc = subprocess.run([java_exe, "-jar", jar_path, "-version"],
                              capture_output=True, text=True, timeout=30)
    except FileNotFoundError:
        sys.exit(f"ERROR: java not found at '{java_exe}'. "
                 f"Pass --java with the full path to java.exe.")
    out = (proc.stdout or "") + (proc.stderr or "")
    if "UnsupportedClassVersionError" in out:
        sys.exit("ERROR: your Java is too old for this PlantUML jar "
                 "(UnsupportedClassVersionError). Use JDK 11+ — pass its "
                 "java.exe via --java, e.g.\n"
                 '  --java "C:\\Program Files\\Eclipse Adoptium\\'
                 'jdk-17.x\\bin\\java.exe"')
    if proc.returncode != 0:
        sys.exit(f"ERROR: PlantUML jar not runnable.\n{out.strip()[:500]}")
    print(f"Toolchain OK: {out.strip().splitlines()[0] if out.strip() else 'jar runs'}")


def compile_plantweb(plantuml_code, retries=4, base_delay=2.0):
    """
    Validate via the plantweb package (remote PlantUML render server).
    This automates exactly the 'paste into an online PlantUML compiler'
    workflow, just programmatically.

    CRITICAL: we distinguish a SYNTAX failure (the diagram is invalid — a
    real negative for Compilation Success Rate) from a NETWORK failure (the
    request didn't complete — NOT evidence about the diagram). Network
    failures return error_type='network' and ok=None so they can be retried
    or excluded, never miscounted as syntactic failures.

    Returns: {ok: bool|None, error_text, error_type}
    """
    if not plantuml_code or "@startuml" not in plantuml_code:
        return {"ok": False, "exit_code": None,
                "error_text": "no @startuml block", "error_type": "no_diagram"}

    try:
        from plantweb.render import render
    except Exception:
        sys.exit("ERROR: plantweb not installed. Run: pip install plantweb")

    last_net_err = None
    for attempt in range(retries):
        try:
            # use_cache=True so re-runs of already-checked diagrams are free
            render(plantuml_code, engine="plantuml", format="svg",
                   cacheopts={"use_cache": True})
            # render() succeeding means the server accepted/parsed it.
            return {"ok": True, "exit_code": 0,
                    "error_text": None, "error_type": None}
        except Exception as e:
            msg = str(e)
            low = msg.lower()
            # Heuristic: server-side syntax errors come back as content
            # mentioning the PlantUML error, not as transport failures.
            is_network = any(k in low for k in
                             ("timeout", "timed out", "connection",
                              "ssl", "max retries", "temporarily",
                              "503", "502", "504", "name resolution",
                              "unreachable", "reset"))
            if is_network:
                last_net_err = msg
                time.sleep(base_delay * (2 ** attempt))
                continue
            # HTTP 400 from the render server
            if "400" in low or "bad request" in low:
                return {"ok": None, "exit_code": 400,
                        "error_text": msg[:500],
                        "error_type": "ambiguous_400"}
            # Other non-network exception => treat as a syntax/validation fail.
            return {"ok": False, "exit_code": 1,
                    "error_text": msg[:500],
                    "error_type": _classify_error(msg)}

    # Exhausted retries on network problems.
    return {"ok": None, "exit_code": None,
            "error_text": f"network failure after {retries} attempts: "
                          f"{last_net_err}",
            "error_type": "network"}


def _classify_error(text):
    """Coarse taxonomy of syntax errors for §3.5.1 reporting."""
    t = text.lower()
    if "syntax error" in t and "?" in t:
        return "unexpected_token"
    if "arrow" in t or "link" in t or "relation" in t:
        return "relationship_syntax"
    if "visibility" in t or "modifier" in t:
        return "visibility_syntax"
    if "expected" in t:
        return "structural_syntax"
    return "other_syntax"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs",
                    help="directory of runs_*.jsonl, or a single .jsonl file")
    ap.add_argument("--out", default="compiled.jsonl")
    ap.add_argument("--plantuml-jar",
                    default=os.getenv("PLANTUML_JAR", "plantuml.jar"))
    ap.add_argument("--java", default=os.getenv("JAVA_EXE", "java"),
                    help="path to java executable (use full path to a JDK 11+ "
                         "java.exe if your default java is too old)")
    ap.add_argument("--backend", default="jar",
                    choices=["jar", "plantweb"],
                    help="compilation backend: 'jar' (local, reproducible) or "
                         "'plantweb' (remote render server; automates the "
                         "online-compiler workflow). Record run date if using "
                         "plantweb, as a proxy for the server version.")
    ap.add_argument("--sleep", type=float, default=1.0,
                    help="seconds to wait between plantweb requests (be polite "
                         "to the render server)")
    ap.add_argument("--no-compile", action="store_true",
                    help="skip the jar call (dry run: extraction + parse only)")
    ap.add_argument("--preflight-only", action="store_true",
                    help="use offline structural checks as the pass/fail "
                         "verdict (no jar needed); useful for testing the "
                         "pipeline. Report this clearly if used for results.")
    args = ap.parse_args()

    use_compiler = not args.no_compile and not args.preflight_only

    if use_compiler and args.backend == "jar":
        if not os.path.exists(args.plantuml_jar):
            sys.exit(f"PlantUML jar not found at {args.plantuml_jar}. "
                     f"Pass --plantuml-jar or set PLANTUML_JAR, or use "
                     f"--backend plantweb / --preflight-only / --no-compile.")
        # Fail fast on a misconfigured toolchain instead of false failures.
        verify_toolchain(args.java, args.plantuml_jar)

    if use_compiler and args.backend == "plantweb":
        try:
            import plantweb  # noqa: F401
            print("Backend: plantweb (remote render server). "
                  "Record today's date as the compiler-version proxy.")
        except Exception:
            sys.exit("ERROR: plantweb not installed. Run: pip install plantweb")

    if os.path.isdir(args.runs):
        files = sorted(glob.glob(os.path.join(args.runs, "runs_*.jsonl")))
    else:
        files = [args.runs]
    if not files:
        sys.exit(f"No runs files found under {args.runs}")

    # resume
    done = set()
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    definitive = not (r.get("compiles") is None
                                      and r.get("error_type") in ("network", "ambiguous_400"))
                    if definitive:
                        done.add((r["model"], r["strategy"], r["exercise_id"]))
                except Exception:
                    pass

    n_total = n_ok = n_network = 0
    with open(args.out, "a", encoding="utf-8") as out_f:
        for path in files:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue          # tolerate blank lines in jsonl
                    rec = json.loads(line)
                    key = (rec["model"], rec["strategy"], rec["exercise_id"])
                    if key in done:
                        continue

                    code = rec.get("plantuml")
                    parsed = parse_plantuml(code or "")
                    pf = preflight(code)

                    if args.no_compile:
                        comp = {"ok": None, "exit_code": None,
                                "error_text": None, "error_type": "skipped"}
                    elif args.preflight_only:
                        comp = {"ok": pf["ok"], "exit_code": None,
                                "error_text": (None if pf["ok"]
                                               else "preflight: " + ",".join(pf["issues"])),
                                "error_type": (None if pf["ok"] else "preflight_fail")}
                    elif not pf["ok"]:
                        comp = {"ok": False, "exit_code": None,
                                "error_text": "preflight: " + ",".join(pf["issues"]),
                                "error_type": "preflight_fail"}
                    elif args.backend == "plantweb":
                        comp = compile_plantweb(code)
                        time.sleep(args.sleep) 
                    else:
                        comp = compile_check(code, args.plantuml_jar,
                                             java_exe=args.java)

                    n_total += 1
                    if comp["ok"]:
                        n_ok += 1
                    if comp.get("error_type") == "network":
                        n_network += 1

                    out_rec = {
                        "exercise_id": rec["exercise_id"],
                        "difficulty": rec.get("difficulty"),
                        "model": rec["model"],
                        "strategy": rec["strategy"],
                        # compilation result 
                        "compiles": comp["ok"],
                        "compile_exit_code": comp["exit_code"],
                        "error_type": comp["error_type"],
                        "error_text": comp["error_text"],
                        "preflight_ok": pf["ok"],
                        "preflight_issues": pf["issues"],
                        # structural snapshot from our parser
                        "plantuml_found": rec.get("plantuml_found"),
                        "n_classes": parsed["n_classes"],
                        "n_attributes": parsed["n_attributes"],
                        "n_methods": parsed["n_methods"],
                        "n_relationships": parsed["n_relationships"],
                        "n_unparsed_lines": len(parsed["unparsed_lines"]),
                        "unparsed_lines": parsed["unparsed_lines"],
                        # carry forward the code for Phase 4
                        "plantuml": code,
                    }
                    out_f.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                    out_f.flush()
                    if comp["ok"] is None and comp.get("error_type") == "network":
                        status = "NETWORK-FAIL (will retry on re-run)"
                    elif comp["ok"] is None:
                        status = "skip-compile"
                    elif comp["ok"]:
                        status = "OK"
                    else:
                        status = f"FAIL/{comp['error_type']}"
                    print(f"  {rec['model']}/{rec['strategy']}/{rec['exercise_id']}: "
                          f"{status}  (cls={parsed['n_classes']} "
                          f"rel={parsed['n_relationships']} "
                          f"unparsed={len(parsed['unparsed_lines'])})")

    if not args.no_compile and not args.preflight_only:
        evaluated = n_total - n_network
        if evaluated > 0:
            print(f"\nCompilation Success Rate (this run): "
                  f"{n_ok}/{evaluated} = {n_ok/evaluated:.1%}")
        if n_network:
            print(f"  ⚠ {n_network} record(s) failed due to NETWORK errors "
                  f"and were excluded from the rate. Re-run to retry them.")
    elif args.preflight_only and n_total:
        print(f"\nPre-flight pass rate (this run): "
              f"{n_ok}/{n_total} = {n_ok/n_total:.1%}")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()