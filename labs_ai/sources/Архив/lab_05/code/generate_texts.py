# -*- coding: utf-8 -*-
"""
Шаг 1. Генерация нового текста большой языковой моделью (Korolev K5).

Для каждой из 7 тем датасета просим модель написать несколько содержательных
текстов. Они сохраняются как .txt в папку ``тексты_gen/<тема>/`` и дальше идут
как новый (тестовый) набор документов для классификации.

API — OpenAI-совместимый, эндпоинт /openai/chat/completions.
Ключ берётся из переменной окружения KOROLEV_API_KEY (в PowerShell: $env:KOROLEV_API_KEY = "...").
"""

import os
import time
from pathlib import Path

import requests

BASE_URL = "https://assistant.korolev-ai.bmstu.ru/openai"
API_KEY = os.environ.get("KOROLEV_API_KEY", "")  # ключ задаётся переменной окружения, в код не пишем
MODEL = "korolev-k5"

# Сколько документов на тему сгенерировать.
DOCS_PER_TOPIC = 10

# Темы = имена папок в "тексты/". Можно задать вручную, чтобы не зависеть от ФС.
TOPICS = [
    "Анамнез",
    "Биохимия крови",
    "Комментаторы",
    "Неорганическая химия",
    "Органическая химия",
    "Спортивная медицина",
    "Ставки на спорт",
]

# Короткая подсказка-«угол» для разнообразия документов внутри одной темы.
ANGLES = [
    "в научно-популярном стиле",
    "как фрагмент учебного пособия",
    "в виде справочной статьи с примерами",
    "как методические рекомендации",
    "в виде обзора с терминами и определениями",
    "как лекция для студентов профильного вуза",
    "в виде аналитической заметки с конкретными примерами",
    "как краткий конспект с ключевыми понятиями",
    "в виде ответа эксперта на типичные вопросы новичков",
    "как описание практического случая с выводами",
]


def generate_one(topic: str, angle: str) -> str:
    """Один запрос к БЯМ: вернуть текст по теме."""
    prompt = (
        f"Напиши связный содержательный текст на русском языке по теме "
        f"«{topic}» {angle}. Объём 300–400 слов, сплошной текст без заголовков, "
        f"списков и markdown. Используй профильную терминологию темы."
    )
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "max_tokens": 900,
        "temperature": 0.9,
    }
    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
    resp = requests.post(
        f"{BASE_URL}/chat/completions", json=payload, headers=headers, timeout=120
    )
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"].strip()


def main() -> None:
    out_root = Path(__file__).resolve().parents[2] / "тексты_gen"
    out_root.mkdir(exist_ok=True)

    for topic in TOPICS:
        topic_dir = out_root / topic
        topic_dir.mkdir(exist_ok=True)
        print(f"Тема: {topic}")
        for i in range(DOCS_PER_TOPIC):
            out_path = topic_dir / f"gen_{i + 1:02d}.txt"
            if out_path.exists() and out_path.stat().st_size > 0:
                print(f"  [{i + 1}] {out_path.name}: уже есть, пропускаю")
                continue
            angle = ANGLES[i % len(ANGLES)]
            text = None
            for attempt in range(3):  # сеть/таймаут — повторяем, не хороним весь прогон
                try:
                    text = generate_one(topic, angle)
                    break
                except Exception as e:
                    print(f"  [{i + 1}] попытка {attempt + 1}: {type(e).__name__}: {e}")
                    time.sleep(2)
            if not text:
                continue
            out_path.write_text(text, encoding="utf-8")
            print(f"  [{i + 1}] {out_path.name}: {len(text)} символов")
            time.sleep(0.5)  # не частить запросами

    print("\nГотово. Сгенерированные тексты лежат в:", out_root)


if __name__ == "__main__":
    main()
