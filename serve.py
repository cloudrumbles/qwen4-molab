import json
import os
import pathlib
import signal
import subprocess
import sys
import time
import urllib.request

WORK = pathlib.Path.home() / "qwen4"
VENV = WORK / "vllm-env"
MODEL_DIR = WORK / "models" / "Qwen4-35B-A3B-NVFP4"
PORT = 8000
PIDFILE = WORK / "server.pgid"
DROP = {"PYTHONPATH", "VIRTUAL_ENV", "VIRTUAL_ENV_PROMPT", "UV_PYTHON", "UV_NO_SYNC", "PYTHONSAFEPATH"}


def clean_env(**extra: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in DROP}
    env.update(extra)
    return env


def vllm_args(mtp: bool = False, max_num_seqs: int = 512, batched_tokens: int = 32768, ple_gpu: bool = False) -> list[str]:
    args = [str(VENV / "bin" / "vllm"), "serve", str(MODEL_DIR),
            "--served-model-name", "qwen4", "--port", str(PORT),
            "--max-model-len", "32768",
            "--kv-cache-dtype", "nvfp4",
            "--attention-config.indexer_kv_dtype", "fp8",
            "--enable-prefix-caching",
            "--max-num-seqs", str(max_num_seqs),
            "--max-num-batched-tokens", str(batched_tokens),
            "--gpu-memory-utilization", "0.92",
            "--reasoning-parser", "qwen4",
            "--trust-remote-code"]
    if ple_gpu:
        args += ["--engram-config", json.dumps({"cpu_offload": False})]
    if mtp:
        args += ["--speculative-config", json.dumps({"method": "mtp", "num_speculative_tokens": 3, "index_share_for_mtp_iteration": True})]
    return args


def stop_server() -> None:
    if not PIDFILE.exists():
        return
    try:
        os.killpg(int(PIDFILE.read_text()), signal.SIGTERM)
    except ProcessLookupError:
        pass
    for _ in range(120):
        try:
            os.killpg(int(PIDFILE.read_text()), 0)
            time.sleep(1)
        except ProcessLookupError:
            break
    PIDFILE.unlink()


def start_server(name: str, args: list[str]) -> subprocess.Popen[bytes]:
    stop_server()
    log = open(WORK / f"server-{name}.log", "ab")
    key = WORK / "api.key"
    extra = {"VLLM_API_KEY": key.read_text().strip()} if key.exists() else {}
    proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=clean_env(**extra))
    PIDFILE.write_text(str(proc.pid))
    return proc


def server_ready(proc: subprocess.Popen[bytes], wait: float = 150) -> bool:
    started = time.monotonic()
    while time.monotonic() - started < wait:
        if proc.poll() is not None:
            return False
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)
            return True
        except Exception:
            time.sleep(5)
    return False


PROFILES = {
    "raw": vllm_args(),
    "plegpu": vllm_args(ple_gpu=True),
    "mtp": vllm_args(mtp=True),
    "prod": vllm_args(),
}

if __name__ == "__main__":
    print(server_ready(start_server(sys.argv[1], PROFILES[sys.argv[1]]), wait=1800))
