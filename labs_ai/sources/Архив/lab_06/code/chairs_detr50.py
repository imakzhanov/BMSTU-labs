# -*- coding: utf-8 -*-
"""Стулья: DETR (ResNet-50), предобучена на COCO. https://huggingface.co/facebook/detr-resnet-50"""

from common import hf_detect, run

MODEL = "facebook/detr-resnet-50"


def detect(img):
    return hf_detect(MODEL, img, "chair")


if __name__ == "__main__":
    run("chairs_detr50", detect)
