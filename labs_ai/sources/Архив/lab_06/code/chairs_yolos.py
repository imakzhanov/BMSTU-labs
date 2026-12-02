# -*- coding: utf-8 -*-
"""Стулья: YOLOS-small (Vision Transformer), предобучена на COCO. https://huggingface.co/hustvl/yolos-small"""

from common import hf_detect, run

MODEL = "hustvl/yolos-small"


def detect(img):
    return hf_detect(MODEL, img, "chair")


if __name__ == "__main__":
    run("chairs_yolos", detect)
