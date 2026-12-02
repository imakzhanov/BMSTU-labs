# -*- coding: utf-8 -*-
"""Запускает все детекторы по очереди (каждый в своём процессе), затем evaluate.py, если есть разметка."""

import subprocess
import sys

from common import ANNOTATIONS, ROOT

SCRIPTS = ["chairs_detr50", "chairs_detr101", "chairs_yolos", "chairs_rtdetr", "chairs_owlv2",
           "ellipse_classic", "ellipse_sam"]

for name in SCRIPTS:
    print(f"\n=== {name} ===", flush=True)
    subprocess.run([sys.executable, str(ROOT / f"{name}.py")], cwd=ROOT)
if ANNOTATIONS.exists():
    subprocess.run([sys.executable, str(ROOT / "evaluate.py")], cwd=ROOT)
else:
    print("\nНет annotations.json - сначала python annotate.py, потом python evaluate.py")
