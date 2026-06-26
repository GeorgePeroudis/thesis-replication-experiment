import argparse
import datetime as dt
import hashlib
import json
import os
import re
import sys
import time

from dotenv import load_dotenv

load_dotenv()

# ----------------------------
# Reproducibility constants
# ----------------------------
TEMPERATURE = 0.0          # greedy decoding
SEED = 42                  # extra determinism lever (provider-dependent)
MAX_TOKENS = 16384
SCRIPT_VERSION = "phase2-v2.0"

# ---------
# Prompts 
# ---------
_ANTI_HALLUCINATION = (
    "Act as a Senior Software Engineer specializing in the design of UML "
    "Class Diagrams. Rely EXCLUSIVELY on the provided text. It is strictly "
    "forbidden to invent or hallucinate classes, attributes, or methods that "
    "are not directly and logically implied by the provided requirements."
)

SYSTEM_PROMPTS = {
    "zero-shot": _ANTI_HALLUCINATION + (
        " Your final output must be EXCLUSIVELY valid PlantUML code, strictly "
        "enclosed within @startuml and @enduml tags. Do not include any "
        "further explanations, introductory, or concluding comments."
    ),
    "cot": _ANTI_HALLUCINATION + (
        " You must explicitly write down your logical analysis first. After "
        "your analysis is complete, your final output must be valid PlantUML "
        "code, strictly enclosed within @startuml and @enduml tags at the very "
        "end of your response."
    ),
}

USER_PROMPTS = {
    "zero-shot": (
        "Analyze the following requirements and directly generate the "
        "PlantUML code.\n\nRequirements:\n{text}"
    ),
    "cot": (
        "Analyze the following requirements by strictly following these "
        "logical steps:\n"
        "1. Identify the nouns that will constitute the base classes.\n"
        "2. Assign the appropriate attributes and methods to each class.\n"
        "3. Define the associations (including generalizations) and their "
        "multiplicities.\n"
        "4. Based on the previous steps, synthesize the final PlantUML code.\n\n"
        "Requirements:\n{text}"
    ),
}


# ---------------------
# PlantUML extraction
# ---------------------
def extract_plantuml(raw_text: str) -> dict:
    if not raw_text:
        return {"found": False, "n_blocks": 0, "plantuml": None}

    # Strip markdown code fences
    cleaned = re.sub(r"```[a-zA-Z]*", "", raw_text)

    blocks = re.findall(r"@startuml.*?@enduml", cleaned, re.DOTALL | re.IGNORECASE)
    if not blocks:
        # Unterminated block: model started @startuml but got cut off.
        if re.search(r"@startuml", cleaned, re.IGNORECASE):
            return {"found": False, "n_blocks": 0, "plantuml": None,
                    "note": "unterminated_startuml"}
        return {"found": False, "n_blocks": 0, "plantuml": None}

    chosen = blocks[-1].strip()
    return {"found": True, "n_blocks": len(blocks), "plantuml": chosen}


# -------------------
# Provider adapters
# -------------------
def _call_openai(model, system_prompt, user_prompt):
    from openai import OpenAI
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    kwargs = dict(
        model=model,
        messages=[{"role": "system", "content": system_prompt},
                  {"role": "user", "content": user_prompt}],
        max_completion_tokens=MAX_TOKENS,
        seed=SEED,
    )
    temp_used = TEMPERATURE
    try:
        resp = client.chat.completions.create(temperature=TEMPERATURE, **kwargs)
    except Exception as e:
        # Some reasoning models accept only the default temperature.
        if "temperature" in str(e).lower():
            resp = client.chat.completions.create(**kwargs)  # default temp
            temp_used = None
        else:
            raise
    u = resp.usage
    return {
        "text": resp.choices[0].message.content,
        "prompt_tokens": getattr(u, "prompt_tokens", None),
        "completion_tokens": getattr(u, "completion_tokens", None),
        "finish_reason": resp.choices[0].finish_reason,
        "temperature_used": temp_used,
        "system_fingerprint": getattr(resp, "system_fingerprint", None),
    }


def _call_anthropic(model, system_prompt, user_prompt):
    import anthropic
    client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
    resp = client.messages.create(
        model=model,
        max_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
        system=system_prompt,
        messages=[{"role": "user", "content": user_prompt}],
    )
    text = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
    return {
        "text": text,
        "prompt_tokens": resp.usage.input_tokens,
        "completion_tokens": resp.usage.output_tokens,
        "finish_reason": resp.stop_reason,
        "temperature_used": TEMPERATURE,
        "system_fingerprint": None,
    }


def _call_google(model, system_prompt, user_prompt):
    import google.generativeai as genai
    genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
    gm = genai.GenerativeModel(model_name=model, system_instruction=system_prompt)
    resp = gm.generate_content(
        user_prompt,
        generation_config={"temperature": TEMPERATURE, "max_output_tokens": MAX_TOKENS},
    )
    um = getattr(resp, "usage_metadata", None)
    return {
        "text": resp.text,
        "prompt_tokens": getattr(um, "prompt_token_count", None),
        "completion_tokens": getattr(um, "candidates_token_count", None),
        "finish_reason": str(resp.candidates[0].finish_reason) if resp.candidates else None,
        "temperature_used": TEMPERATURE,
        "system_fingerprint": None,
    }


def _call_deepseek(model, system_prompt, user_prompt):
    from openai import OpenAI
    client = OpenAI(api_key=os.getenv("DEEPSEEK_API_KEY"),
                    base_url="https://api.deepseek.com")
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system_prompt},
                  {"role": "user", "content": user_prompt}],
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
    )
    u = resp.usage
    return {
        "text": resp.choices[0].message.content,
        "prompt_tokens": getattr(u, "prompt_tokens", None),
        "completion_tokens": getattr(u, "completion_tokens", None),
        "finish_reason": resp.choices[0].finish_reason,
        "temperature_used": TEMPERATURE,
        "system_fingerprint": None,
    }


PROVIDERS = {
    "openai": _call_openai,
    "anthropic": _call_anthropic,
    "google": _call_google,
    "deepseek": _call_deepseek,
}


def call_with_retries(provider, model, system_prompt, user_prompt, retries=4):
    fn = PROVIDERS[provider]
    last_err = None
    for attempt in range(retries):
        t0 = time.time()
        try:
            out = fn(model, system_prompt, user_prompt)
            out["latency_s"] = round(time.time() - t0, 3)
            out["error"] = None
            return out
        except Exception as e:
            last_err = str(e)
            print(f"  API error (attempt {attempt+1}/{retries}): {e}",
                  file=sys.stderr)
            time.sleep(2 ** attempt)
    return {"text": None, "error": last_err, "latency_s": None,
            "prompt_tokens": None, "completion_tokens": None,
            "finish_reason": "exception", "temperature_used": None,
            "system_fingerprint": None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", required=True, choices=PROVIDERS.keys())
    ap.add_argument("--model", required=True,
                    help="exact API model string (recorded verbatim)")
    ap.add_argument("--strategy", required=True, choices=["zero-shot", "cot"])
    ap.add_argument("--dataset", default="dataset.json")
    ap.add_argument("--outdir", default="runs")
    ap.add_argument("--sleep", type=float, default=1.5)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    with open(args.dataset, "r", encoding="utf-8") as f:
        exercises = json.load(f)

    safe_model = re.sub(r"[^a-zA-Z0-9_.-]", "_", args.model)
    out_path = os.path.join(
        args.outdir, f"runs_{args.provider}_{safe_model}_{args.strategy}.jsonl"
    )

    # Resume
    done = set()
    if os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    done.add(json.loads(line)["exercise_id"])
                except Exception:
                    pass
    print(f"{len(done)} already completed for this configuration.")

    sys_prompt = SYSTEM_PROMPTS[args.strategy]

    for ex in exercises:
        if ex["id"] in done:
            print(f"skip {ex['id']} (done)")
            continue

        print(f"-> {ex['id']} | difficulty={ex.get('difficulty')} | "
              f"{args.provider}/{args.model}/{args.strategy}")

        user_prompt = USER_PROMPTS[args.strategy].format(text=ex["text"])
        result = call_with_retries(args.provider, args.model, sys_prompt, user_prompt)
        extracted = extract_plantuml(result.get("text"))

        record = {
            # identity
            "exercise_id": ex["id"],
            "difficulty": ex.get("difficulty"),
            "provider": args.provider,
            "model": args.model,
            "strategy": args.strategy,
            # generation outputs
            "raw_response": result.get("text"),
            "plantuml": extracted["plantuml"],
            "plantuml_found": extracted["found"],
            "n_uml_blocks": extracted["n_blocks"],
            "extraction_note": extracted.get("note"),
            # metadata needed for Phase-5 statistics
            "prompt_tokens": result.get("prompt_tokens"),
            "completion_tokens": result.get("completion_tokens"),
            "response_char_len": len(result["text"]) if result.get("text") else 0,
            "uml_char_len": len(extracted["plantuml"]) if extracted["plantuml"] else 0,
            "latency_s": result.get("latency_s"),
            "finish_reason": result.get("finish_reason"),
            "api_error": result.get("error"),
            # reproducibility provenance
            "temperature_requested": TEMPERATURE,
            "temperature_used": result.get("temperature_used"),
            "seed": SEED,
            "system_fingerprint": result.get("system_fingerprint"),
            "prompt_hash": hashlib.sha256(
                (sys_prompt + user_prompt).encode("utf-8")).hexdigest()[:16],
            "script_version": SCRIPT_VERSION,
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        }

        # Append-only write: crash-safe, never rewrites the whole file.
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        if not extracted["found"]:
            print(f"   WARNING: no valid PlantUML extracted ({extracted.get('note','')})")

        time.sleep(args.sleep)

    print(f"Done. Records in {out_path}")


if __name__ == "__main__":
    main()