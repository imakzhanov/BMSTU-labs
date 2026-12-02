# -*- coding: utf-8 -*-
"""Стулья: RT-DETR (ResNet-50), предобучена на COCO. https://huggingface.co/PekingU/rtdetr_r50vd"""

from common import hf_detect, run

MODEL = "PekingU/rtdetr_r50vd"


def detect(img):
    return hf_detect(MODEL, img, "chair")


if __name__ == "__main__":
    run("chairs_rtdetr", detect)
