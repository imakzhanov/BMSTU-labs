"""Run the final Lab 1 prototypes on common, deterministic corpus subsets."""

import argparse
import ctypes
import json
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from ctypes import wintypes
from pathlib import Path


CODE = Path(__file__).resolve().parents[3] / "code"
sys.path.insert(0, str(CODE))
from run_all import PIPELINES


FORMATS = {".txt", ".docx", ".odt", ".html", ".htm"}


class MemoryCounters(ctypes.Structure):
    _fields_ = [
        ("size", wintypes.DWORD), ("page_faults", wintypes.DWORD),
        ("peak_working_set", ctypes.c_size_t), ("working_set", ctypes.c_size_t),
        ("peak_paged_pool", ctypes.c_size_t), ("paged_pool", ctypes.c_size_t),
        ("peak_nonpaged_pool", ctypes.c_size_t), ("nonpaged_pool", ctypes.c_size_t),
        ("pagefile", ctypes.c_size_t), ("peak_pagefile", ctypes.c_size_t),
    ]


def run_script(script, corpus, output):
    get_memory = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
    get_memory.argtypes = [wintypes.HANDLE, ctypes.POINTER(MemoryCounters), wintypes.DWORD]
    get_memory.restype = wintypes.BOOL
    memory = MemoryCounters()
    memory.size = ctypes.sizeof(memory)
    start = time.perf_counter()
    with subprocess.Popen(
        [sys.executable, str(script), "--input", str(corpus), "--output", str(output)],
        cwd=script.parent.parent, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        encoding="utf-8", errors="replace",
    ) as process:
        stdout, stderr = process.communicate()
        elapsed = time.perf_counter() - start
        if process.returncode:
            raise RuntimeError(f"{script.name}: {stdout}\n{stderr}")
        if not get_memory(int(process._handle), ctypes.byref(memory), memory.size):
            raise ctypes.WinError(ctypes.get_last_error())
    return {"script": script.name, "seconds": elapsed,
            "peak_working_set_mib": memory.peak_working_set / (1024 * 1024)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sizes", type=int, nargs="+", default=[10, 20, 30, 40, 50])
    args = parser.parse_args()
    if sys.platform != "win32":
        parser.error("working-set measurement requires Windows")
    corpus = args.input.resolve()
    documents = sorted(path for path in corpus.rglob("*")
                       if path.is_file() and path.suffix.lower() in FORMATS
                       and not any(part.startswith((".", "~$"))
                                   for part in path.relative_to(corpus).parts))
    if not all(0 < count <= len(documents) for count in args.sizes):
        parser.error("each corpus size must be between 1 and the number of documents")
    result = {"system": platform.platform(), "python": platform.python_version(), "runs": []}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="labs-ai-benchmark-") as temporary:
        base = Path(temporary)
        for count in args.sizes:
            subset = base / f"input-{count}"
            for path in documents[:count]:
                destination = subset / path.relative_to(corpus)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, destination)
            for model, scripts in PIPELINES.items():
                steps = []
                for name in scripts:
                    steps.append(run_script(CODE / model / name,
                                            subset, base / f"out-{count}-{model}"))
                result["runs"].append({"documents": count,
                                       "model": "korolev" if model == "korolev-ai" else model,
                                       "steps": steps})
                args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
                print(f"{count} documents: {model}", flush=True)


if __name__ == "__main__":
    main()
