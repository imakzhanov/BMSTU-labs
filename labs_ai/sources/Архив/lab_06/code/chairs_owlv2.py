# -*- coding: utf-8 -*-
"""Стулья: OWLv2 - детектор по текстовому запросу (zero-shot), не привязан к классам COCO.
https://huggingface.co/google/owlv2-base-patch16-ensemble"""

from common import MIN_SCORE, hf_pipeline, nms, run, to_pil

MODEL = "google/owlv2-base-patch16-ensemble"
QUERY = ["a chair"]


def detect(img):
    out = hf_pipeline("zero-shot-object-detection", MODEL)(
        to_pil(img), candidate_labels=QUERY, threshold=MIN_SCORE)
    dets = [
        {"box": [o["box"]["xmin"], o["box"]["ymin"], o["box"]["xmax"], o["box"]["ymax"]],
         "score": round(float(o["score"]), 4)}
        for o in out
    ]
    return nms(dets, 0.5)  # OWL выдаёт много перекрывающихся рамок


if __name__ == "__main__":
    run("chairs_owlv2", detect, draw_score=0.2)  # у OWLv2 шкала оценок ниже, чем у DETR
