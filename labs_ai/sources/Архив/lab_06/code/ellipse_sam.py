# -*- coding: utf-8 -*-
"""Эллипсы: нейросеть Segment Anything (SAM) выделяет маски объектов, OpenCV проверяет, что маска
похожа на эллипс (cv2.fitEllipse + IoU контура и эллипса).
https://huggingface.co/facebook/sam-vit-base"""

import cv2
import numpy as np

from common import MIN_SCORE, ellipse_det, fit_ellipse, hf_pipeline, nms, resize_max, run, to_pil

MODEL = "facebook/sam-vit-base"
MIN_AREA = 0.002  # доля площади кадра: мельче - не считаем
MAX_AREA = 0.8


def detect(img):
    small, k = resize_max(img, 768)  # SAM на CPU медленный
    h, w = small.shape[:2]
    masks = hf_pipeline("mask-generation", MODEL, device="cpu")(to_pil(small), points_per_batch=64)["masks"]
    dets = []
    for m in masks:
        m = np.asarray(m, np.uint8)
        if not MIN_AREA * h * w < m.sum() < MAX_AREA * h * w:
            continue
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue
        r = fit_ellipse(max(cnts, key=cv2.contourArea), small.shape, MIN_AREA * h * w)
        if r and r[1] >= MIN_SCORE:
            dets.append(ellipse_det(r[0], r[1], k))
    return nms(dets, 0.5)


if __name__ == "__main__":
    run("ellipse_sam", detect, draw_score=0.4)
