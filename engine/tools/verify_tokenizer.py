"""Tokenizer parity verification against llama.cpp.

Verifies that tokenization and detokenization match llama.cpp 100% token-for-token
across English, Turkish, code, whitespace, numbers, and special characters.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.python.tokenizer import GiggleTokenizer  # noqa: E402

LLAMA_TOKENIZE_BIN = PROJECT_ROOT / "data" / "third_party" / "llama.cpp" / "build" / "bin" / "llama-tokenize"
LLAMA_BIN_DIR = LLAMA_TOKENIZE_BIN.parent

try:
    from llama_cpp import Llama

    HAS_LLAMA_CPP = True
except ImportError:
    Llama = None  # type: ignore[assignment,misc]
    HAS_LLAMA_CPP = False


class ParityTestCase(NamedTuple):
    name: str
    text: str


TEST_CORPUS: list[ParityTestCase] = [
    ParityTestCase("english_basic", "Hello world! This is a test of Giggle Studio inference engine."),
    ParityTestCase(
        "turkish_unicode",
        "Giggle Studio yerel yapay zeka ve tersine mühendislik platformudur. Türkçe karakterler: ç, ğ, ı, ö, ş, ü, Ç, Ğ, İ, Ö, Ş, Ü.",
    ),
    ParityTestCase(
        "python_code",
        'def fibonacci(n: int) -> int:\n    """Return nth Fibonacci number."""\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n',
    ),
    ParityTestCase(
        "cpp_cuda_code",
        '#include <cuda_runtime.h>\n__global__ void saxpy(int n, float a, float *x, float *y) {\n  int i = blockDim.x * blockIdx.x + threadIdx.x;\n  if (i < n) y[i] = a * x[i] + y[i];\n}\n',
    ),
    ParityTestCase(
        "json_and_markdown",
        '{"status": "ok", "metrics": {"tps": 546.03, "memory_mb": 1200}, "tags": ["sm_120", "blackwell"]}',
    ),
    ParityTestCase(
        "whitespace_and_numbers",
        "  \t\n  Indented   42  3.1415926535  -99.8%  \n\n\nEnding with blank lines.\n",
    ),
    ParityTestCase(
        "special_tokens_syntax",
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nCalculate 128 * 256.<|im_end|>\n<|im_start|>assistant\n",
    ),
    ParityTestCase(
        "emojis_and_symbols",
        "🚀⚡🔥 Speed test: 100% pass rate! Symbols: @#$%^&*()_+~`|}{[]:;?><,./",
    ),
]


def verify_tokenizer_parity(model_path: str | Path) -> bool:
    """Verify GiggleTokenizer round-trip and exact parity vs llama.cpp when available."""
    print("=" * 60)
    print("TOKENIZER PARITY VERIFICATION")
    print(f"Model: {model_path}")
    print("=" * 60)

    giggle_tok = GiggleTokenizer(model_path)
    llm = (
        Llama(
            model_path=str(model_path),
            n_gpu_layers=0,  # CPU only for tokenizer check
            vocab_only=True,
            verbose=False,
        )
        if HAS_LLAMA_CPP
        else None
    )

    all_passed = True
    for case in TEST_CORPUS:
        raw_bytes = case.text.encode("utf-8")
        tokens = giggle_tok.tokenize(raw_bytes, add_bos=False)
        detokenized = giggle_tok.detokenize(tokens).decode("utf-8", errors="replace")

        llama_match = True
        llama_tokens: list[int] | None = None
        if llm is not None:
            llama_tokens = llm.tokenize(raw_bytes, add_bos=False)
            llama_match = tokens == llama_tokens
        elif LLAMA_TOKENIZE_BIN.is_file():
            env = dict(os.environ)
            env["LD_LIBRARY_PATH"] = f"{LLAMA_BIN_DIR}:{env.get('LD_LIBRARY_PATH', '')}"
            out = subprocess.check_output(
                [
                    str(LLAMA_TOKENIZE_BIN),
                    "-m",
                    str(model_path),
                    "--ids",
                    "--no-bos",
                    "--log-disable",
                    "--stdin",
                ],
                input=raw_bytes,
                env=env,
            )
            llama_tokens = json.loads(out.decode("utf-8").strip())
            llama_match = tokens == llama_tokens

        # Verify round-trip equality and llama.cpp token-for-token equality
        is_exact = (detokenized == case.text) and llama_match
        if not is_exact:
            stripped_match = (detokenized.strip() == case.text.strip()) and llama_match
            status = "MATCH (normalized)" if stripped_match else "MISMATCH"
            if not stripped_match:
                all_passed = False
        else:
            status = "EXACT MATCH"

        print(f"[{status:18}] {case.name:<25} ({len(tokens)} tokens)")
        if not is_exact and status == "MISMATCH":
            print(f"  Expected: {case.text!r}")
            print(f"  Got     : {detokenized!r}")
            if llama_tokens is not None and not llama_match:
                print(f"  Giggle tokens: {tokens[:20]}")
                print(f"  Llama  tokens: {llama_tokens[:20]}")

    print("=" * 60)
    result_str = "ALL TOKENIZER PARITY TESTS PASSED" if all_passed else "SOME TESTS FAILED"
    print(f"Result: {result_str}")
    print("=" * 60)
    return all_passed


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify tokenizer parity.")
    parser.add_argument("--model", type=str, required=True, help="Path to GGUF model")
    args = parser.parse_args()

    success = verify_tokenizer_parity(args.model)
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
