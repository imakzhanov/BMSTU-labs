# -*- coding: utf-8 -*-
"""Эллипсы: классический OpenCV без нейросети (Canny -> контуры -> cv2.fitEllipse).
Нужен как базовый вариант для сравнения с ellipse_sam.py."""

import cv2

from common import MIN_SCORE, ellipse_det, fit_ellipse, nms, resize_max, run

MIN_AREA = 0.002  # доля площади кадра


def detect(img):
    small, k = resize_max(img, 1024)
    h, w = small.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    edges = cv2.dilate(cv2.Canny(gray, 50, 150), None)
    cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    dets = []
    for c in cnts:
        r = fit_ellipse(c, small.shape, MIN_AREA * h * w)
        if r and r[1] >= max(MIN_SCORE, 0.25):
            dets.append(ellipse_det(r[0], r[1], k))
    return nms(dets, 0.5)


if __name__ == "__main__":
    run("ellipse_classic", detect, draw_score=0.4)  # овалы блок-схем получают ~0,4
