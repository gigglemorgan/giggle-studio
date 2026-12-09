"""Giggle Studio native CUDA inference backend ("giggle-engine").

Directly executes GGUF models on Blackwell sm_120 using Giggle Engine.
Strictly isolated from llama.cpp: never imports or uses llama_cpp.
"""

from __future__ import annotations

import codecs
import gc
import logging
import time
from collections.abc import Generator
from pathlib import Path
from typing import Any

from app.inference.base import InferenceBackend

logger = logging.getLogger("giggle_backend")

try:
    from engine.python.giggle_engine import GiggleEngine
    from engine.python.tokenizer import GiggleTokenizer

    HAS_GIGGLE_ENGINE = True
except Exception as e:
    logger.warning("Giggle Engine not available: %s", e)
    HAS_GIGGLE_ENGINE = False


class GiggleBackend(InferenceBackend):
    """Executes models using Giggle Studio's open-source (Apache-2.0) CUDA C++ engine."""

    def __init__(self) -> None:
        super().__init__()
        self.engine: Any | None = None
        self.tokenizer: GiggleTokenizer | None = None
        self.eos_token_ids: set[int] = {151643, 151644, 151645, 2, 0}

    def load(self, model_path: str, config: dict[str, Any]) -> dict[str, Any]:
        if not HAS_GIGGLE_ENGINE:
            raise RuntimeError(
                "giggle-engine derlenmemiş veya kullanılamıyor. "
                "Lütfen önce engine/ modülünü derleyin veya model yükleme penceresinden llama.cpp backend'ini manuel seçin."
            )

        self.unload()
        start_time = time.time()

        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"Model dosyası bulunamadı: {model_path}")

        n_ctx = int(config.get("n_ctx", 2048))
        precision = str(config.get("precision", "native")).lower()
        host_embd = bool(config.get("host_embd", False))

        logger.info(
            "Loading %s into Giggle Engine (precision=%s, max_ctx=%d, host_embd=%s)...",
            path.name,
            precision,
            n_ctx,
            host_embd,
        )

        self.tokenizer = GiggleTokenizer(path)
        self.eos_token_ids.update(self.tokenizer.eos_token_ids)

        self.engine = GiggleEngine(
            model_path=str(path),
            precision=precision,
            max_seq_len=n_ctx,
            host_embd=host_embd,
        )

        load_time = time.time() - start_time
        vram_bytes = self.engine.vram_usage_bytes

        self.is_active = True
        self.current_model_path = str(path)
        self.current_config = {
            **config,
            "backend": "giggle-engine",
            "vram_bytes": vram_bytes,
            "load_time_sec": load_time,
            "engine_config": self.engine.config,
        }

        logger.info(
            "Giggle Engine loaded %s in %.2fs (VRAM: %.1f MB)",
            path.name,
            load_time,
            vram_bytes / (1024 * 1024),
        )

        return {
            "model": path.name,
            "backend": "giggle-engine",
            "status": "loaded",
            "load_time": load_time,
            "vram_bytes": vram_bytes,
            "config": self.current_config,
        }

    def unload(self) -> None:
        if self.engine is not None:
            try:
                self.engine.close()
            except Exception:
                pass
            self.engine = None

        if self.tokenizer is not None:
            self.tokenizer = None

        self.is_active = False
        self.current_model_path = None
        self.current_config = {}
        gc.collect()

    def generate_stream(
        self,
        prompt: str,
        sampling_params: dict[str, Any],
    ) -> Generator[dict[str, Any], None, None]:
        if not self.is_active or self.engine is None:
            raise RuntimeError("Cannot generate: Giggle Engine model is not loaded.")

        if self.tokenizer is None:
            raise RuntimeError("Cannot generate: Tokenizer is not available.")

        prompt_tokens: list[int] = self.tokenizer.tokenize(prompt.encode("utf-8"))
        if not prompt_tokens:
            bos = self.tokenizer.token_bos()
            prompt_tokens = [bos if bos is not None else 151643]

        max_tokens = int(sampling_params.get("max_tokens", 256))
        start_time = time.time()

        # Prefill prompt (token-by-token until M4 batched prefill)
        self.engine.reset_kv_cache()
        next_token, _ = self.engine.prefill_sample(prompt_tokens, return_logits=False)
        ttft = time.time() - start_time

        cur_pos = len(prompt_tokens)
        generated_count = 0
        utf8_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

        for _ in range(max_tokens):
            generated_count += 1
            if next_token in self.eos_token_ids:
                tail = utf8_decoder.decode(b"", final=True)
                if tail:
                    yield {
                        "token": tail,
                        "token_id": next_token,
                        "done": False,
                        "stats": {
                            "ttft_ms": ttft * 1000.0,
                            "tokens_per_second": 0.0,
                            "tokens_generated": generated_count,
                        },
                    }
                break

            token_bytes = self.tokenizer.detokenize([next_token])
            token_str = utf8_decoder.decode(token_bytes, final=False)

            t0 = time.time()
            next_token_next, _ = self.engine.decode_step(next_token, cur_pos)
            dt = time.time() - t0
            tps = 1.0 / dt if dt > 0 else 0.0
            next_token = next_token_next
            cur_pos += 1

            yield {
                "token": token_str,
                "token_id": next_token,
                "done": False,
                "stats": {
                    "ttft_ms": ttft * 1000.0,
                    "tokens_per_second": tps,
                    "tokens_generated": generated_count,
                },
            }

        total_time = time.time() - start_time
        avg_tps = generated_count / total_time if total_time > 0 else 0.0

        yield {
            "token": "",
            "done": True,
            "stats": {
                "total_tokens": generated_count,
                "total_time_sec": total_time,
                "tokens_per_second": avg_tps,
                "ttft_ms": ttft * 1000.0,
            },
        }

    def get_info(self) -> dict[str, Any]:
        if not self.is_active or self.engine is None:
            return {"active": False, "backend": "giggle-engine"}

        return {
            "active": True,
            "backend": "giggle-engine",
            "model_path": self.current_model_path,
            "vram_bytes": self.engine.vram_usage_bytes,
            "config": self.current_config,
        }
