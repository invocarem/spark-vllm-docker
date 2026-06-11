#!/usr/bin/env python3
"""Run ``vllm bench serve`` with defaults for a vLLM OpenAI-compatible server (typical :8000).

vLLM's bench client needs a **tokenizer** (HF repo or local snapshot path) to synthesize random
prompts, and a **served model id** for the ``model`` field in API requests. This wrapper passes:

* ``--model`` / ``--served-model-name`` — served id (from ``--model`` here, env, or ``GET /v1/models``).
* ``--tokenizer`` — HF repo or path (``--tokenizer`` / ``--hf-model`` / ``VLLM_BENCH_TOKENIZER``).

Run inside a vLLM container that has this repo mounted at ``/workspace`` (see
``containers/run-docker-vllm.sh``), or from the host if ``vllm`` is on PATH and the server is reachable.

Env (optional): VLLM_BENCH_BASE_URL, VLLM_BENCH_BACKEND, VLLM_BENCH_ENDPOINT,
VLLM_BENCH_DATASET, VLLM_BENCH_NUM_PROMPTS, VLLM_BENCH_RANDOM_INPUT_LEN,
VLLM_BENCH_RANDOM_OUTPUT_LEN, VLLM_BENCH_SERVED_MODEL (API id),
VLLM_BENCH_HF_MODEL / VLLM_BENCH_TOKENIZER (tokenizer repo or path),
VLLM_BENCH_MAX_CONCURRENCY.

For SGLang throughput, use ``sglang_benchmark.py``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request

DEFAULT_BASE = os.environ.get("VLLM_BENCH_BASE_URL", "http://127.0.0.1:8000")
DEFAULT_BACKEND = os.environ.get("VLLM_BENCH_BACKEND", "openai-chat")
DEFAULT_ENDPOINT = os.environ.get("VLLM_BENCH_ENDPOINT", "/v1/chat/completions")
# Fallback when the served name is not a valid HF repo; override for your model.
DEFAULT_TOKENIZER = os.environ.get("VLLM_BENCH_TOKENIZER", "Qwen/Qwen2.5-0.5B-Instruct")

_DATASETS_WITH_RANDOM_LEN = frozenset({"random", "random-ids", "image"})


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_optional_int(name: str) -> int | None:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def fetch_served_model_id(base_url: str, timeout_sec: float = 15.0) -> str | None:
    url = base_url.rstrip("/") + "/v1/models"
    try:
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw = resp.read().decode()
        data = json.loads(raw)
        rows = data.get("data")
        if not isinstance(rows, list) or len(rows) == 0:
            return None
        first = rows[0]
        if isinstance(first, dict) and isinstance(first.get("id"), str):
            return first["id"]
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError, OSError):
        return None
    return None


def resolve_vllm_bench_argv() -> list[str]:
    vllm_bin = shutil.which("vllm")
    if vllm_bin:
        return [vllm_bin, "bench", "serve"]
    print(
        "vllm_benchmark.py: `vllm` CLI not found on PATH. "
        "Run this inside your vLLM Docker image or a venv with vllm installed.",
        file=sys.stderr,
    )
    raise SystemExit(127)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Thin wrapper around `vllm bench serve` for a vLLM OpenAI-compatible server.",
    )
    p.add_argument(
        "--base-url",
        default=DEFAULT_BASE,
        help=f"Server base URL (default {DEFAULT_BASE!r} or VLLM_BENCH_BASE_URL).",
    )
    p.add_argument(
        "--backend",
        default=DEFAULT_BACKEND,
        help=f"bench backend (default {DEFAULT_BACKEND!r} or VLLM_BENCH_BACKEND).",
    )
    p.add_argument(
        "--endpoint",
        default=DEFAULT_ENDPOINT,
        help=f"API path (default {DEFAULT_ENDPOINT!r} or VLLM_BENCH_ENDPOINT).",
    )
    p.add_argument(
        "--dataset-name",
        default=os.environ.get("VLLM_BENCH_DATASET", "random"),
        help="Dataset name (default: random, or VLLM_BENCH_DATASET).",
    )
    p.add_argument(
        "--num-prompts",
        type=int,
        default=_env_int("VLLM_BENCH_NUM_PROMPTS", 20),
        help="Prompt count (default 20 or VLLM_BENCH_NUM_PROMPTS).",
    )
    p.add_argument(
        "--random-input-len",
        type=int,
        default=_env_int("VLLM_BENCH_RANDOM_INPUT_LEN", 128),
        help="For random/image datasets: input tokens (default 128).",
    )
    p.add_argument(
        "--random-output-len",
        type=int,
        default=_env_int("VLLM_BENCH_RANDOM_OUTPUT_LEN", 128),
        help="For random/image datasets: output tokens (default 128).",
    )
    p.add_argument(
        "--max-concurrency",
        type=int,
        default=_env_optional_int("VLLM_BENCH_MAX_CONCURRENCY"),
        help="Cap concurrent requests (optional; VLLM_BENCH_MAX_CONCURRENCY).",
    )
    p.add_argument(
        "--model",
        default=os.environ.get("VLLM_BENCH_SERVED_MODEL", "")
        or os.environ.get("VLLM_BENCH_MODEL", "")
        or "",
        metavar="SERVED_ID",
        help="Served model id for the API (VLLM_BENCH_SERVED_MODEL / VLLM_BENCH_MODEL); optional if /v1/models works.",
    )
    p.add_argument(
        "--hf-model",
        default=os.environ.get("VLLM_BENCH_HF_MODEL", "") or "",
        metavar="HF_REPO_OR_PATH",
        help="Tokenizer HF repo or local path (VLLM_BENCH_HF_MODEL); default: --tokenizer.",
    )
    p.add_argument(
        "--tokenizer",
        default=DEFAULT_TOKENIZER,
        help=(
            "Tokenizer repo or path for synthetic prompts (VLLM_BENCH_TOKENIZER). "
            "Use the HF id or snapshot directory for the model you serve."
        ),
    )
    return p


def main() -> None:
    parser = build_parser()
    args, rest = parser.parse_known_args()

    tokenizer = (args.tokenizer or "").strip() or DEFAULT_TOKENIZER
    hf_tokenizer = (args.hf_model or "").strip() or tokenizer

    served = (args.model or "").strip() or os.environ.get("VLLM_BENCH_SERVED_MODEL", "").strip()
    if not served:
        served = fetch_served_model_id(args.base_url) or ""

    if not served:
        print(
            "vllm_benchmark.py: could not resolve served model id. Set --model, VLLM_BENCH_SERVED_MODEL, "
            "or ensure GET {}/v1/models returns a model.".format(args.base_url.rstrip("/")),
            file=sys.stderr,
        )
        raise SystemExit(2)

    cmd: list[str] = [
        *resolve_vllm_bench_argv(),
        "--backend",
        args.backend,
        "--base-url",
        args.base_url,
        "--endpoint",
        args.endpoint,
        "--dataset-name",
        args.dataset_name,
        "--model",
        served,
        "--served-model-name",
        served,
        "--tokenizer",
        hf_tokenizer,
        "--num-prompts",
        str(args.num_prompts),
    ]

    if args.dataset_name in _DATASETS_WITH_RANDOM_LEN:
        cmd.extend(
            [
                "--random-input-len",
                str(args.random_input_len),
                "--random-output-len",
                str(args.random_output_len),
            ]
        )

    if args.max_concurrency is not None:
        cmd.extend(["--max-concurrency", str(args.max_concurrency)])

    cmd.extend(rest)

    print("+ " + " ".join(cmd), file=sys.stderr)
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
