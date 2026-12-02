#!/usr/bin/env python3
"""Generate RNA portrait text with the OpenAI Responses API from a frozen, anonymized prompt list."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

ENDPOINT = "https://api.openai.com/v1/responses"
MODELS_ENDPOINT = "https://api.openai.com/v1/models"
EFFORTS = ("none", "low", "medium", "high", "xhigh", "max")
TEXT = {"type": "string"}


def obj(fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


STATE = obj({
    "state_name": TEXT, "rna_program_hypothesis": TEXT,
    "evidence_gene_ids": {"type": "array", "items": TEXT},
    "rationale": TEXT, "uncertainty": TEXT,
})
SCHEMA = obj({"portrait": TEXT, "states": {"type": "array", "items": STATE}, "limitations": TEXT})


def encoded(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")


def digest(data):
    return hashlib.sha256(encoded(data)).hexdigest()


def request_for(job, model, budget, effort=None):
    if "formatted" in job:
        match = re.fullmatch(
            r"<\|im_start\|>system\n(.*?)<\|im_end\|>\n<\|im_start\|>user\n(.*?)"
            r"<\|im_end\|>\n<\|im_start\|>assistant\n", job["formatted"], re.DOTALL)
        if not match:
            raise ValueError("Unrecognized input role format")
        instructions, evidence = match.groups()
    else:
        instructions, evidence = job["instructions"], job["input"]
    if not all(isinstance(x, str) and x.strip() and "<|im_" not in x for x in (instructions, evidence)):
        raise ValueError("Invalid instructions or evidence")
    payload = {"model": model, "instructions": instructions, "input": evidence, "store": False,
            "max_output_tokens": budget,
            "text": {"format": {"type": "json_schema", "name": "rna_portrait",
                                "strict": True, "schema": SCHEMA}}}
    if effort is not None:
        payload["reasoning"] = {"effort": effort}
    return payload


def atomic_write(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(encoded(data) + b"\n")
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def check_network(opener):
    # An unsigned GET checks the same HTTPS route without sending credentials or a case.
    request = Request(MODELS_ENDPOINT, headers={"Accept": "application/json"})
    try:
        with opener.open(request, timeout=15) as response:
            status = response.status
            body = json.load(response)
            valid = status == 200 and isinstance(body, dict) and body.get("object") == "list"
    except HTTPError as error:
        with error:
            if error.code != 401:
                raise RuntimeError(f"OpenAI network preflight returned HTTP {error.code}") from None
            status = error.code
            body = json.load(error)
            valid = isinstance(body, dict) and isinstance(body.get("error"), dict)
    except (URLError, OSError) as error:
        reason = getattr(error, "reason", error)
        raise RuntimeError(f"OpenAI network preflight failed ({type(reason).__name__})") from None
    if not valid:
        raise RuntimeError("Unexpected response from OpenAI network preflight")
    return {"checked_at_utc": datetime.now(timezone.utc).isoformat(), "http_status": status}


def call_api(payload, key, opener):
    request = Request(ENDPOINT, data=encoded(payload), method="POST",
                      headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    with opener.open(request, timeout=300) as response:
        return json.load(response), response.headers.get("x-request-id")


def record_for(payload, response, request_id):
    content = [c for item in response.get("output", []) if item.get("type") == "message"
               for c in item.get("content", [])]
    text = "".join(c.get("text", "") for c in content if c.get("type") == "output_text")
    status = response.get("status", "unknown")
    if status == "completed":
        if any(c.get("type") == "refusal" for c in content):
            status = "refused"
        else:
            try:
                candidate = json.loads(text)
                if not isinstance(candidate, dict) or set(candidate) != {"portrait", "states", "limitations"}:
                    raise ValueError("Object shape")
                if not all(isinstance(candidate[k], str) for k in ("portrait", "limitations")) or not isinstance(candidate["states"], list):
                    raise ValueError("Portrait fields")
                for state in candidate["states"]:
                    if not isinstance(state, dict) or set(state) != set(STATE["required"]):
                        raise ValueError("State fields")
                    if not all(isinstance(state[k], str) for k in STATE["required"] if k != "evidence_gene_ids"):
                        raise ValueError("State text")
                    ids = state["evidence_gene_ids"]
                    if not isinstance(ids, list) or not all(isinstance(g, str) for g in ids):
                        raise ValueError("Evidence list")
            except (ValueError, TypeError):
                status = "invalid_output"
    return {"status": status, "api_request_id": request_id, "payload_sha256": digest(payload),
            "requested_model": payload["model"], "text": text, "response": response}


def run(prompts, output, model, budget, key):
    manifest = {"endpoint": ENDPOINT, "model": model, "max_output_tokens": budget,
                "case_requests": {k: digest(v) for k,v in prompts.items()}}
    reasoning = next(iter(prompts.values())).get("reasoning")
    if reasoning:
        manifest["reasoning_effort"] = reasoning["effort"]
    opener = build_opener(NoRedirect())
    output.mkdir(parents=True, exist_ok=True)
    with (output / "run.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        spec = output / "manifest.json"
        if spec.exists() and json.loads(spec.read_bytes()) != manifest:
            raise ValueError("Different inputs or configuration: choose a new output directory")
        if not spec.exists():
            if any(p.name != "run.lock" for p in output.iterdir()):
                raise ValueError("Output directory already contains other records")
            atomic_write(spec, manifest)
        for case, payload in prompts.items():
            result = output / (case + ".response.json")
            pending = output / (case + ".pending.json")
            if result.exists():
                saved = json.loads(result.read_bytes())
                if saved["payload_sha256"] != digest(payload):
                    raise ValueError("Saved response does not match input")
                print(case, saved["status"], "(saved)", flush=True)
                continue
            if pending.exists():
                raise RuntimeError("Previous request has unknown delivery status for " + case)
            network = check_network(opener)
            atomic_write(pending, {"case": case, "payload_sha256": digest(payload), "network_check": network})
            try:
                response, rid = call_api(payload, key, opener)
            except HTTPError as exc:
                # Unambiguous rejection. A manual resumption can retry after a configuration fix.
                if exc.code in (400, 401, 403, 404, 422, 429):
                    pending.unlink()
                raise RuntimeError("OpenAI HTTP " + str(exc.code) + " for " + case) from None
            saved = record_for(payload, response, rid)
            saved["network_check"] = network
            atomic_write(result, saved)
            pending.unlink()
            print(case, saved["status"], flush=True)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="?")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL"))
    parser.add_argument("--reasoning-effort", choices=EFFORTS, default=os.getenv("OPENAI_REASONING_EFFORT"))
    parser.add_argument("--max-output-tokens", type=int,
                        default=os.getenv("OPENAI_MAX_OUTPUT_TOKENS", "8192"))
    parser.add_argument("--dry-run", action="store_true", help="Validate requests offline; no charges")
    parser.add_argument("--check-network", action="store_true", help="Check HTTPS to OpenAI without a key or samples")
    args = parser.parse_args()
    if args.check_network:
        result = check_network(build_opener(NoRedirect()))
        print(f"OpenAI reachable over verified HTTPS (HTTP {result['http_status']}); no sample sent")
        return
    if args.inputs is None:
        parser.error("Supply an input file or use --check-network")
    if args.max_output_tokens < 1:
        parser.error("Output budget must be positive")
    if not args.dry_run and (not args.model or args.out is None):
        parser.error("Set OPENAI_MODEL or --model, and supply --out")
    effort = args.reasoning_effort
    if effort is None:
        spec = args.out / "manifest.json" if args.out else None
        if spec is not None and spec.is_file():
            effort = json.loads(spec.read_bytes()).get("reasoning_effort")
        elif args.model == "gpt-6.2-sol":
            effort = "medium"
    if effort is not None and effort not in EFFORTS:
        parser.error("Unsupported reasoning effort")
    prompts = {}
    for job in json.loads(args.inputs.read_bytes()):
        case = job["case"]
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", case) or case in prompts:
            raise ValueError("Invalid or duplicate case ID")
        prompts[case] = request_for(job, args.model or "offline-placeholder", args.max_output_tokens, effort)
    if not prompts:
        raise ValueError("No inputs")
    if args.dry_run:
        print(f"{len(prompts)} prompt records formatted; model={args.model or 'offline-placeholder'}; "
              f"reasoning_effort={effort or 'model default'}; max_output_tokens={args.max_output_tokens}; zero API calls")
        return
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        parser.error("OPENAI_API_KEY is missing from the runner environment")
    run(prompts, args.out, args.model, args.max_output_tokens, key)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, OSError, KeyError) as exc:
        sys.exit(str(exc))
