import os
import sys
import traceback

# Ensure backend root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from app.inference.base import InferenceBackend
from app.inference.protocol import (
    WorkerResponse,
    parse_command,
    serialize_message,
)


def emit_response(resp: WorkerResponse) -> None:
    sys.stdout.write(serialize_message(resp))
    sys.stdout.flush()


def _create_backend(requested_backend: str) -> InferenceBackend:
    """Lazily instantiate only the selected backend so the other is never imported."""
    if requested_backend == "giggle-engine":
        from app.inference.giggle_backend import GiggleBackend

        return GiggleBackend()
    from app.inference.llama_backend import LlamaCppBackend

    return LlamaCppBackend()


def main() -> None:
    backend: InferenceBackend | None = None
    emit_response(
        WorkerResponse(status="ok", data={"msg": "Worker process ready", "pid": os.getpid()})
    )

    while True:
        try:
            line = sys.stdin.readline()
            if not line:
                break  # EOF, parent closed pipe

            cmd = parse_command(line)

            if cmd.action == "ping":
                info = backend.get_info() if backend is not None else {"active": False}
                emit_response(WorkerResponse(status="ok", data={"pong": True, "info": info}))

            elif cmd.action == "load":
                model_path = cmd.payload.get("model_path")
                if not model_path:
                    emit_response(WorkerResponse(status="error", error="Missing model_path"))
                    continue

                requested_backend = str(cmd.payload.get("backend", "llama-cpp"))
                if requested_backend == "giggle-engine":
                    if backend is None or backend.get_info().get("backend") != "giggle-engine":
                        if backend is not None:
                            backend.unload()
                        backend = _create_backend("giggle-engine")
                else:
                    if backend is None or backend.get_info().get("backend") == "giggle-engine":
                        if backend is not None:
                            backend.unload()
                        backend = _create_backend("llama-cpp")

                load_res = backend.load(model_path, cmd.payload)
                emit_response(WorkerResponse(status="ok", data=load_res))

            elif cmd.action == "unload":
                if backend is not None:
                    backend.unload()
                emit_response(WorkerResponse(status="ok", data={"msg": "Unloaded"}))

            elif cmd.action == "generate":
                if backend is None:
                    emit_response(WorkerResponse(status="error", error="No model loaded"))
                    continue
                prompt = cmd.payload.get("prompt", "")
                sampling = cmd.payload.get("sampling", {})

                for chunk in backend.generate_stream(prompt, sampling):
                    emit_response(WorkerResponse(status="stream", data=chunk))

                emit_response(WorkerResponse(status="done"))

            elif cmd.action == "info":
                info = backend.get_info() if backend is not None else {"active": False}
                emit_response(WorkerResponse(status="ok", data=info))

            else:
                emit_response(WorkerResponse(status="error", error=f"Unknown action: {cmd.action}"))

        except Exception as e:
            tb = traceback.format_exc()
            emit_response(WorkerResponse(status="error", error=str(e), data={"traceback": tb}))


if __name__ == "__main__":
    main()
