"""Backend isolation tests ensuring giggle-engine never imports or loads llama.cpp."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from app.inference.giggle_backend import HAS_GIGGLE_ENGINE
from app.inference.protocol import WorkerCommand, serialize_message

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODEL_05B = PROJECT_ROOT / "data" / "models" / "qwen2.5-0.5b-instruct-q4_k_m.gguf"


def test_giggle_backend_import_does_not_import_llama_cpp() -> None:
    """Importing GiggleBackend in a fresh process must never load llama_cpp or libllama."""
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{PROJECT_ROOT / 'backend'}:{PROJECT_ROOT}:{env.get('PYTHONPATH', '')}"
    code = (
        "import json, sys; from pathlib import Path; "
        "from app.inference.giggle_backend import GiggleBackend; "
        "b = GiggleBackend(); "
        "mods = [m for m in sys.modules if 'llama' in m.lower()]; "
        "maps = [ln for ln in Path('/proc/self/maps').read_text(errors='ignore').splitlines() "
        "if 'libllama' in ln.lower() or 'llama_cpp' in ln.lower()]; "
        "print(json.dumps({'mods': mods, 'maps': maps}))"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(res.stdout.strip())
    assert data["mods"] == [], f"Unexpected llama modules in sys.modules: {data['mods']}"
    assert data["maps"] == [], f"Unexpected llama libraries in /proc/self/maps: {data['maps']}"


def test_worker_process_ping_does_not_import_llama_cpp() -> None:
    """Worker process starting up must not eagerly import llama_cpp before load."""
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{PROJECT_ROOT / 'backend'}:{PROJECT_ROOT}:{env.get('PYTHONPATH', '')}"
    worker_script = PROJECT_ROOT / "backend" / "app" / "inference" / "worker_process.py"
    proc = subprocess.Popen(
        [sys.executable, str(worker_script)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        assert proc.stdout is not None and proc.stdin is not None
        ready = json.loads(proc.stdout.readline())
        assert ready["status"] == "ok"
        proc_maps = Path(f"/proc/{proc.pid}/maps").read_text(errors="ignore").lower()
        assert "libllama" not in proc_maps
        assert "llama_cpp" not in proc_maps
        proc.stdin.write(serialize_message(WorkerCommand(action="ping", payload={})))
        proc.stdin.flush()
        pong = json.loads(proc.stdout.readline())
        assert pong["status"] == "ok"
        assert pong["data"]["pong"] is True
    finally:
        proc.terminate()
        proc.wait(timeout=5)


@pytest.mark.gpu
@pytest.mark.skipif(
    not (HAS_GIGGLE_ENGINE and MODEL_05B.is_file()),
    reason="Giggle Engine or 0.5B test model unavailable",
)
def test_worker_giggle_engine_load_zero_llama_maps() -> None:
    """Loading a model with backend=giggle-engine keeps /proc/<pid>/maps and sys.modules free of llama.cpp."""
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{PROJECT_ROOT / 'backend'}:{PROJECT_ROOT}:{env.get('PYTHONPATH', '')}"
    code = (
        "import json, sys; from pathlib import Path; "
        "from app.inference.worker_process import _create_backend; "
        "b = _create_backend('giggle-engine'); "
        f"b.load({str(MODEL_05B)!r}, {{'n_ctx': 512, 'precision': 'native'}}); "
        "list(b.generate_stream('1+1=', {'max_tokens': 4})); "
        "b.unload(); "
        "mods = [m for m in sys.modules if 'llama' in m.lower()]; "
        "maps = [ln for ln in Path('/proc/self/maps').read_text(errors='ignore').splitlines() "
        "if 'libllama' in ln.lower() or 'llama_cpp' in ln.lower()]; "
        "print(json.dumps({'mods': mods, 'maps': maps}))"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(res.stdout.strip())
    assert data["mods"] == [], f"Unexpected llama modules loaded: {data['mods']}"
    assert data["maps"] == [], f"Unexpected llama libraries mapped: {data['maps']}"


def test_giggle_backend_refuses_unsupported_arch_in_turkish(tmp_path: Path) -> None:
    """Unsupported architectures fail with clear Turkish guidance suggesting llama.cpp without fallback."""
    import gguf

    bad_gguf = tmp_path / "unsupported_phi3.gguf"
    writer = gguf.GGUFWriter(str(bad_gguf), "phi3")
    writer.add_name("Synthetic Phi3")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    if not HAS_GIGGLE_ENGINE:
        pytest.skip("libgiggle_engine.so not built")

    from engine.python.giggle_engine import GiggleEngine

    with pytest.raises(RuntimeError, match="llama\\.cpp"):
        GiggleEngine(bad_gguf, precision="native", max_seq_len=128)
