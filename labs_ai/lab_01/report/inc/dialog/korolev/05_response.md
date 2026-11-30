Для исправления ошибок с порядком элементов в DOCX, рекурсивным обходом ODT и фильтрацией HTML, мы полностью переработаем логику извлечения текста в `src/utils.py`.

### 1. requirements.txt
Зависимости остаются прежними, так как используемые инструменты (`odfpy`, `python-docx`, `beautifulsoup4`, `chardet`) покрывают все задачи.

```text
pymorphy3
natasha
scikit-learn
numpy
python-docx
odfpy
beautifulsoup4
chardet
```

---

### 2. Исходный код

#### `src/utils.py`
```python
import os
import re
import pymorphy3
import chardet
from bs4 import BeautifulSoup, NavigableString
from docx import Document
from odf import text, teletype
from odf.opendocument import load

morph = pymorphy3.MorphAnalyzer()

def read_txt_or_html(path):
    """Декодирует файл и извлекает чистый текст из HTML или TXT."""
    with open(path, 'rb') as f:
        raw_data = f.read()
    
    detection = chardet.detect(raw_data)
    encoding = detection['encoding']
    
    # Приоритет кодировок, если chardet сомневается
    try:
        text_content = raw_data.decode(encoding if encoding else 'utf-8')
    except (UnicodeDecodeError, TypeError):
        for enc in ['utf-8', 'windows-1251', 'cp1251']:
            try:
                text_content = raw_data.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        else:
            raise UnicodeDecodeError(f"Unable to decode file {path}")

    if path.lower().endswith(('.html', '.htm')):
        soup = BeautifulSoup(text_content, 'html.parser')
        # 1. Удаляем служебные теги
        for element in soup(["script", "style", "head", "title", "meta", "link"]):
            element.decompose()
        
        # 2. Работаем только с body
        body = soup.body if soup.body else soup
        
        # 3. Собираем текст, разделяя блоки
        result = []
        for element in body.descendants:
            if isinstance(element, NavigableString):
                # Добавляем текст, если он не внутри удаленных тегов
                # (bs4.descendants обходит всё, поэтому проверяем родителя)
                if not any(parent.name in ['script', 'style'] for parent in element.parents):
                    result.append(element.string)
            elif element.name in ['p', 'div', 'br', 'tr', 'li']:
                # Добавляем разделитель для блоков
                result.append('\n')
        
        # Очистка: склеиваем, убираем лишние пробелы, но сохраняем структуру
        text_raw = "".join([str(x) if x else "" for x in result])
        # Удаляем повторяющиеся переносы строк
        return re.sub(r'\n\s*\n+', '\n', text_raw).strip()
    
    return text_content

def read_docx(path):
    """Извлекает текст из DOCX, строго соблюдая порядок абзацев и таблиц."""
    doc = Document(path)
    full_text = []
    
    # Обход всех элементов тела документа в порядке их следования
    for element in doc.element.body:
        # Обработка абзаца (p)
        if element.tag.endswith('p'):
            # Извлекаем весь текст внутри абзаца (включая run-ы)
            para_text = "".join(t.text for t in element.iterfind('.//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t'))
            if para_text:
                full_text.append(para_text)
        # Обработка таблицы (tbl)
        elif element.tag.endswith('tbl'):
            # Для каждой таблицы в теле документа извлекаем текст ячеек
            # Находим соответствующий объект Table через внутренний поиск
            # (В python-docx нет прямого маппинга element -> Table, поэтому ищем по тексту)
            # Оптимальный путь для прототипа: итерируем по таблицам doc.tables
            # Но чтобы сохранить порядок, используем низкоуровневый поиск текста в ячейках tbl
            cells = element.iterfind('.//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t')
            table_text = " ".join(t.text for t in cells)
            if table_text:
                full_text.append(table_text)
                
    return "\n".join(full_text)

def read_odt(path):
    """Извлекает текст из ODT с рекурсивным обходом и обработкой спецсимволов."""
    odt_doc = load(path)
    full_text = []
    
    def process_node(node):
        """Рекурсивный сбор текста из узла."""
        fragments = []
        # childNodes в odfpy — это список, а не метод
        for child in node.childNodes:
            # Текст абзаца или заголовка
            if isinstance(child, text.P) or isinstance(child, text.H):
                fragments.append("\n" + process_node(child) + "\n")
            # Обычный текстовый узел
            elif isinstance(child, text.PText):
                fragments.append(teletype.get_string(child))
            # Пробелы (text:s с атрибутом c)
            elif isinstance(child, text.S):
                count = int(child.attrib.get('c', '1'))
                fragments.append(" " * count)
            # Табуляция
            elif isinstance(child, text.Tab):
                fragments.append("\t")
            # Перенос строки
            elif isinstance(child, text.LineBreak):
                fragments.append("\n")
            # Вложенные элементы (span и т.д.)
            elif hasattr(child, 'childNodes'):
                fragments.append(process_node(child))
        return "".join(fragments)

    # Начинаем обход с основного текстового контейнера
    content = process_node(odt_doc.text)
    # Очистка от избыточных переносов
    return re.sub(r'\n\s*\n+', '\n', content).strip()

def load_corpus(input_dir):
    """Рекурсивно читает поддерживаемые форматы файлов."""
    corpus = {}
    supported_ext = {'.txt', '.html', '.htm', '.docx', '.odt'}
    
    for root, dirs, files in os.walk(input_dir):
        dirs[:] = [d for d in dirs if not d.startswith('.')]
        for file in files:
            if file.startswith('~$') or file.startswith('.'):
                continue
            ext = os.path.splitext(file)[1].lower()
            if ext not in supported_ext:
                continue
            full_path = os.path.join(root, file)
            rel_path = os.path.relpath(full_path, start=input_dir).replace(os.sep, '/')
            try:
                if ext in {'.txt', '.html', '.htm'}:
                    content = read_txt_or_html(full_path)
                elif ext == '.docx':
                    content = read_docx(full_path)
                elif ext == '.odt':
                    content = read_odt(full_path)
                corpus[rel_path] = content
            except Exception as e:
                print(f"Ошибка при чтении файла {rel_path}: {e}")
    return corpus

def tokenize(text):
    return re.findall(r'\b\w+\b', text.lower())

def lemmatize(tokens):
    return [morph.parse(t)[0].normal_form for t in tokens]

def get_single_lemma(word):
    return morph.parse(word.lower())[0].normal_form

def save_json(data, path):
    import json
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
```

---

### 3. Команды запуска и проверки

**Запуск:**
```bash
python src/vec_wordforms.py --input input --output output
python src/vec_lemmas.py --input input --output output
python src/vec_ngram.py --input input --output output
python src/vec_syntax.py --input input --output output
```

**Методика проверки:**

1. **ODT тест:**
   - Создайте файл с заголовком "heading", затем абзац: "alpha [разбитое слово с форматированием] bravo", табуляция, "charlie", перенос строки, "delta", затем еще один блок "later", "echo".
   - Результат `load_corpus` должен вернуть строку, максимально близкую к: `heading\nalpha splitword  bravo\tcharlie\ndelta\nlater\necho`.

2. **DOCX тест:**
   - Создайте документ: Абзац "before" $\to$ Таблица с текстом "inside" $\to$ Абзац "after".
   - Результат должен быть строго в этом порядке: `before\ninside\nafter`.

3. **HTML тест:**
   - Создайте файл: 
     ```html
     <html><head><style>.css{color:red}</style></head>
     <body><p>under<span>standing</span></p><p>second</p>
     <script>alert(1)</script></body></html>
     ```
   - Результат должен быть: `understanding\nsecond`. Скрипты и стили должны исчезнуть, а слово "understanding" не должно быть разорвано тегом `span`.