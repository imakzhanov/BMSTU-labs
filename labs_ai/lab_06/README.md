# ЛР6. Детекция стульев и эллипсов

Стулья ищут DETR ResNet-50, YOLOS-tiny и RT-DETR R18. Эллипсы ищет OpenCV. Метрики стульев считаются по количеству объектов в кадре, метрики эллипсов — по наличию объекта в кадре. Разметка находится в `code/labels.csv`.

```powershell
python -m pip install -r requirements.txt
python code/run_all.py "D:\datasets\КомпЗрение"
```

Без аргумента скрипт использует `CV_IMAGES` или `code/data/`. В эту папку нужны оригиналы изображений из `labels.csv`. Готовые метрики и размеченные изображения лежат в `code/results/`.
