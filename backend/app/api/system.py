import gc
import os
import re
import shutil
import subprocess
import sys
from typing import Any

from fastapi import APIRouter

from app.core.config import settings
from app.core.logger import redact_dict
from app.utils.hardware import HardwareDetector

router = APIRouter(prefix="/system", tags=["System"])


@router.get("/status")
async def get_system_status() -> dict[str, Any]:
    """Returns real-time GPU and host telemetry."""
    metrics = HardwareDetector.get_all_metrics()
    return {
        "status": "ok",
        "app": {
            "name": settings.app.name,
            "version": settings.app.version,
            "author": settings.app.author,
            "language": settings.app.language,
        },
        "telemetry": metrics,
    }


@router.get("/doctor")
async def run_doctor_diagnostics() -> dict[str, Any]:
    """Executes environment & hardware diagnostics with privacy redaction."""
    checks: list[dict[str, Any]] = []

    # 1. Python runtime
    py_version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    py_ok = sys.version_info >= (3, 11)
    checks.append(
        {
            "name": "Python Sürümü",
            "target": "Python >= 3.11",
            "measured": py_version,
            "status": "pass" if py_ok else "fail",
            "fix": "Sisteminizde Python 3.11 veya 3.12 kurulu olmalıdır." if not py_ok else None,
        }
    )

    # 2. NVIDIA GPU & NVML
    gpu_info = HardwareDetector.get_nvidia_device_info()
    if gpu_info.get("available"):
        checks.append(
            {
                "name": "NVIDIA GPU Tespiti",
                "target": "NVIDIA GPU (Blackwell / Ada / Ampere)",
                "measured": f"{gpu_info.get('name')} (Index: {gpu_info.get('index')})",
                "status": "pass",
                "fix": None,
            }
        )
    else:
        checks.append(
            {
                "name": "NVIDIA GPU Tespiti",
                "target": "NVIDIA GPU",
                "measured": gpu_info.get("error", "Bulunamadı"),
                "status": "warn",
                "fix": "NVIDIA sürücülerinin (>= 550) ve pynvml kütüphanesinin kurulu olduğunu kontrol edin.",
            }
        )

    # 3. CUDA Toolkit (NVCC compiler >= 12.8 for Giggle Engine / sm_120)
    cuda_home = os.environ.get("CUDA_HOME")
    nvcc_path = shutil.which("nvcc")
    if not nvcc_path and cuda_home:
        candidate = os.path.join(cuda_home, "bin", "nvcc")
        if os.path.exists(candidate):
            nvcc_path = candidate
    if not nvcc_path:
        for fallback_dir in ["/usr/local/cuda-13.0/bin/nvcc", "/usr/local/cuda/bin/nvcc"]:
            if os.path.exists(fallback_dir):
                nvcc_path = fallback_dir
                break

    nvcc_version_tuple = (0, 0)
    nvcc_version_str = "Bulunamadı"
    if nvcc_path:
        try:
            ver_out = subprocess.check_output([nvcc_path, "--version"], text=True)
            m = re.search(r"release\s+([0-9]+)\.([0-9]+)", ver_out)
            if m:
                nvcc_version_tuple = (int(m.group(1)), int(m.group(2)))
                nvcc_version_str = (
                    f"CUDA {nvcc_version_tuple[0]}.{nvcc_version_tuple[1]} ({nvcc_path})"
                )
        except Exception:
            pass

    nvcc_ok = nvcc_version_tuple >= (12, 8)
    checks.append(
        {
            "name": "CUDA Toolkit (NVCC)",
            "target": "nvcc >= 12.8 (Turing sm_75 .. Blackwell sm_120)",
            "measured": nvcc_version_str,
            "status": "pass" if nvcc_ok else "fail",
            "fix": None
            if nvcc_ok
            else "Giggle Engine için CUDA Toolkit >= 12.8 gereklidir (RTX 5070 Blackwell sm_120 mimarisi). "
            "CUDA_HOME ortam değişkenini ayarlayın (örn. CUDA_HOME=/opt/cuda veya /usr/local/cuda) veya CUDA Toolkit 12.8+ kurun.",
        }
    )

    # 3a. NVIDIA Driver & Detected GPU Compute Capability
    gpu_summary = "GPU algılanamadı"
    gpu_status = "warn"
    gpu_fix: str | None = (
        "NVIDIA sürücüsünün kurulu olduğundan emin olun (CUDA 13.x >= 580, CUDA 12.8 >= 570; minimum sm_75 Turing)."
    )
    smi_bin = shutil.which("nvidia-smi")
    if smi_bin:
        try:
            smi_out = subprocess.check_output(
                [
                    smi_bin,
                    "--query-gpu=name,driver_version,compute_cap,memory.total",
                    "--format=csv,noheader",
                ],
                text=True,
                timeout=5,
            ).strip()
            if smi_out:
                first = smi_out.splitlines()[0].split(",")
                gpu_name = first[0].strip() if len(first) > 0 else "Unknown"
                drv_str = first[1].strip() if len(first) > 1 else "0.0"
                cc_str = first[2].strip() if len(first) > 2 else "0.0"
                mem_str = first[3].strip() if len(first) > 3 else "?"
                drv_major = int(drv_str.split(".")[0]) if drv_str and drv_str.split(".")[0].isdigit() else 0
                cc_parts = cc_str.split(".")
                cc_num = (
                    int(cc_parts[0]) * 10 + int(cc_parts[1])
                    if len(cc_parts) >= 2 and cc_parts[0].isdigit() and cc_parts[1].isdigit()
                    else 0
                )
                min_drv = 580 if nvcc_version_tuple[0] >= 13 else 570
                drv_ok = drv_major >= min_drv
                cc_ok = cc_num >= 75
                gpu_summary = f"{gpu_name} | Sürücü: {drv_str} | Compute Capability: sm_{cc_num} ({mem_str})"
                if drv_ok and cc_ok:
                    gpu_status = "pass"
                    gpu_fix = None
                elif not cc_ok:
                    gpu_status = "fail"
                    gpu_fix = f"Algılanan sm_{cc_num} < minimum sm_75 (Turing ve üzeri gerekir)."
                else:
                    gpu_status = "warn"
                    gpu_fix = f"CUDA {nvcc_version_tuple[0]}.{nvcc_version_tuple[1]} için sürücü >= {min_drv} önerilir (mevcut: {drv_str})."
        except Exception as exc:
            gpu_summary = f"nvidia-smi sorgu hatası: {exc}"

    checks.append(
        {
            "name": "NVIDIA GPU Sürücüsü & Compute Capability",
            "target": "sm_75+ ve uyumlu sürücü (CUDA 13.x >= 580, 12.8 >= 570)",
            "measured": gpu_summary,
            "status": gpu_status,
            "fix": gpu_fix,
        }
    )

    # 3b. Giggle Engine build & backend isolation check
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
    engine_so = os.path.join(project_root, "engine", "build", "libgiggle_engine.so")
    has_engine_so = os.path.exists(engine_so)
    isolation_cmd = [
        sys.executable,
        "-c",
        (
            "import sys; from pathlib import Path; "
            "from app.inference.giggle_backend import GiggleBackend; "
            "assert not any('llama' in m.lower() for m in sys.modules); "
            "maps = Path('/proc/self/maps').read_text(errors='ignore').lower(); "
            "assert 'libllama' not in maps and 'llama_cpp' not in maps"
        ),
    ]
    isolation_ok = False
    isolation_detail = "libgiggle_engine.so bulunamadı"
    if has_engine_so:
        try:
            env = os.environ.copy()
            backend_dir = os.path.join(project_root, "backend")
            env["PYTHONPATH"] = f"{backend_dir}:{project_root}:{env.get('PYTHONPATH', '')}"
            proc = subprocess.run(
                isolation_cmd,
                env=env,
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            isolation_ok = proc.returncode == 0
            isolation_detail = (
                "İzole (libgiggle_engine.so hazır, sys.modules & /proc/maps temiz)"
                if isolation_ok
                else f"İzolasyon hatası: {proc.stderr.strip()[:120]}"
            )
        except Exception as e:
            isolation_detail = f"Kontrol hatası: {e}"

    checks.append(
        {
            "name": "Giggle Engine İzolasyonu (Deneysel)",
            "target": "libgiggle_engine.so + sıfır llama.cpp yüklemesi",
            "measured": isolation_detail,
            "status": "pass" if (has_engine_so and isolation_ok) else "warn",
            "fix": None
            if (has_engine_so and isolation_ok)
            else "engine/ modülünü CMake ile derleyin ve GiggleBackend'in llama_cpp içermediğini doğrulayın.",
        }
    )

    # 4. Memory & VRAM Margin
    metrics = HardwareDetector.get_all_metrics()
    ram_mb = metrics["system"]["ram_total_mb"]
    ram_avail = metrics["system"]["ram_available_mb"]
    checks.append(
        {
            "name": "Sistem Belleği (RAM)",
            "target": ">= 16 GB",
            "measured": f"Toplam: {ram_mb} MB, Kullanılabilir: {ram_avail} MB",
            "status": "pass" if ram_mb >= 14000 else "warn",
            "fix": "16 GB altındaki RAM miktarlarında büyük modeller çalıştırılırken takas (swap) alanı kullanılabilir.",
        }
    )

    # 4. Bubblewrap Sandbox
    bwrap_path = shutil.which("bwrap")
    checks.append(
        {
            "name": "Bubblewrap İzolasyon Katmanı",
            "target": "/usr/bin/bwrap",
            "measured": bwrap_path or "Yok",
            "status": "pass" if bwrap_path else "warn",
            "fix": "Dağıtımınıza göre bubblewrap paketini yükleyin (Arch/CachyOS: sudo pacman -S bubblewrap | Ubuntu/Debian: sudo apt install bubblewrap | Fedora: sudo dnf install bubblewrap)."
            if not bwrap_path
            else None,
        }
    )

    # 5. Linux Unshare
    unshare_path = shutil.which("unshare")
    checks.append(
        {
            "name": "Unshare Çekirdek Alanları",
            "target": "/usr/bin/unshare",
            "measured": unshare_path or "Yok",
            "status": "pass" if unshare_path else "warn",
            "fix": "util-linux paketi kurulu olmalıdır." if not unshare_path else None,
        }
    )

    # 6. Disk Alanı
    disk_free = metrics["system"]["disk_free_gb"]
    checks.append(
        {
            "name": "Veri Diski Boş Alan",
            "target": ">= 20 GB",
            "measured": f"{disk_free} GB Boş",
            "status": "pass" if disk_free >= 20.0 else "warn",
            "fix": "Model indirmeleri ve fine-tuning işlemleri için diskte en az 20 GB boş yer açınız.",
        }
    )

    # 7. Reverse Engineering Araçları (Static Check)
    for tool_name, pkg in [
        ("radare2", "radare2"),
        ("ghidra", "ghidra"),
        ("capa", "capa"),
        ("yara", "yara"),
    ]:
        tool_bin = shutil.which(tool_name)
        checks.append(
            {
                "name": f"Tersine Mühendislik: {tool_name}",
                "target": f"{tool_name} ikili dosyası",
                "measured": tool_bin or "Kurulu değil (isteğe bağlı)",
                "status": "pass" if tool_bin else "info",
                "fix": f"Gelişmiş analiz için isteğe bağlı olarak {pkg} kurabilirsiniz."
                if not tool_bin
                else None,
            }
        )

    report = {
        "status": "healthy" if all(c["status"] in ("pass", "info") for c in checks) else "warning",
        "checks": checks,
    }
    # Ensure all output is redacted
    return redact_dict(report)


@router.post("/free-memory")
async def free_memory() -> dict[str, Any]:
    """Deterministically cleans memory, garbage collects, and returns latest stats."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()  # type: ignore[no-untyped-call]
    except ImportError:
        pass

    metrics = HardwareDetector.get_all_metrics()
    return {
        "status": "success",
        "message_tr": "Bellek başarıyla temizlendi.",
        "telemetry": metrics,
    }
