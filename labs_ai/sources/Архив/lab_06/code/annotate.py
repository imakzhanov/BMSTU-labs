# -*- coding: utf-8 -*-
"""
Ручная разметка эталона: для каждого изображения сначала обводятся стулья, затем эллипсы.
В окне: тянуть мышью прямоугольник, Enter/Пробел - принять рамку, Esc - закончить с этим классом.
Уже размеченные изображения пропускаются, файл сохраняется после каждого изображения.
Ничего не нашли на изображении - сразу Esc.
"""

import json

import cv2

from common import ANNOTATIONS, image_paths, read_image

KINDS = (("chair", "СТУЛЬЯ"), ("ellipse", "ЭЛЛИПСЫ"))
SCREEN = (1400, 850)


def main() -> None:
    gt = json.loads(ANNOTATIONS.read_text(encoding="utf-8")) if ANNOTATIONS.exists() else {}
    for path in image_paths():
        if path.stem in gt:
            continue
        img = read_image(path)
        k = max(img.shape[1] / SCREEN[0], img.shape[0] / SCREEN[1], 1.0)
        view = cv2.resize(img, None, fx=1 / k, fy=1 / k) if k > 1 else img.copy()
        item = {}
        for kind, title in KINDS:
            shown = view.copy()
            cv2.putText(shown, f"{path.name}: {title}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            rois = cv2.selectROIs("annotate", shown, showCrosshair=False)
            item[kind] = [[round(x * k), round(y * k), round((x + w) * k), round((y + h) * k)]
                          for x, y, w, h in rois]
        gt[path.stem] = item
        ANNOTATIONS.write_text(json.dumps(gt, ensure_ascii=False, indent=1), encoding="utf-8")
        print(path.name, {kind: len(v) for kind, v in item.items()})
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
