Для реализации поддержки форматов `.docx`, `.odt` и `.html` нам потребуются дополнительные библиотеки: `python-docx` для Word, `odfpy` для OpenDocument и `beautifulsoup4` для HTML. Также мы внедрим механизм определения кодировки для текстовых файлов.

### 1. Обновленный requirements.txt
Добавлены библиотеки для парсинга документов и определения кодировок.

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

**Команды установки:**
```bash
pip install -r requirements.txt
```

---

### 2. Измененные файлы

В данной итерации меняется только общий модуль `src/utils.py`, так как вся логика чтения и первичной обработки сосредоточена в нем. Остальные скрипты (`vec_wordforms.py`, `vec_lemmas.py`, `vec_ngram.py`, `vec_syntax.py`) остаются без изменений, так как они используют функцию `load_corpus`, которая теперь возвращает данные в том же формате, но из разных типов файлов.

#### `src/utils.py`
```python
import os
import re
import pymorphy3
import chardet
from bs4 import BeautifulSoup
from docx import Document
from odf import text, teletype
from odf.opendocument import load

morph = pymorphy3.MorphAnalyzer()

def read_txt_or_html(path):
    """Читает текстовый файл или HTML с определением кодировки."""
    with open(path, 'rb') as f:
        raw_data = f.read()
    
    # Определяем кодировку (UTF-8 или Windows-1251)
    detection = chardet.detect(raw_data)
    encoding = detection['encoding']
    if encoding not in ['utf-8', 'windows-1251', 'cp1251']:
        # Если chardet ошибся или не уверен, пробуем по приоритету
        for enc in ['utf-8', 'windows-1251']:
            try:
                text_content = raw_data.decode(enc)
                return text_content
            except UnicodeDecodeError:
                continue
        raise UnicodeDecodeError(f"Unable to decode file {path}")

    text_content = raw_data.decode(encoding)
    
    if path.lower().endswith(('.html', '.htm')):
        soup = BeautifulSoup(text_content, 'html.parser')
        # Удаляем скрипты и стили
        for script_or_style in soup(["script", "style"]):
            script_or_style.decompose()
        # get_text с разделителем для сохранения структуры
        return soup.get_text(separator=' ', strip=True)
    
    return text_content

def read_docx(path):
    """Извлекает текст из абзацев и таблиц DOCX."""
    doc = Document(path)
    full_text = []
    # Собираем все элементы в порядке их следования (упрощенно через итерацию по телу)
    for block in doc.element.body:
        # Если это абзац
        if block.tag.endswith('p'):
            text_val = "".join(t.text for t in block.iterfind('.//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t'))
            full_text.append(text_val)
        # Если это таблица
        elif block.tag.endswith('tbl'):
            # Для таблиц используем высокоуровневый API docx
            # Но так как мы итерируем по телам, проще найти таблицу в документе
            pass 
    # Для надежности по таблицам используем стандартный обход:
    all_text = []
    for para in doc.paragraphs:
        all_text.append(para.text)
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                all_text.append(cell.text)
    return "\n".join(all_text)

def read_odt(path):
    """Извлекает текст из ODT с сохранением порядка."""
    odt_doc = load(path)
    all_text = []
    # Ищем все текстовые элементы в правильном порядке
    for element in odt_doc.getElementsByType(text.P):
        # Извлекаем все текстовые узлы внутри абзаца (включая вложенные span и т.д.)
        para_text = []
        for node in element.childNodes():
            if isinstance(node, text.PText):
                para_text.append(teletype.get_string(node))
            elif hasattr(node, 'childNodes'):
                # Рекурсивно для вложенных элементов
                para_text.append(" ".join([teletype.get_string(n) for n in node.childNodes() if isinstance(n, text.PText)]))
        all_text.append("".join(para_text))
    return "\n".join(all_text)

def load_corpus(input_dir):
    """Рекурсивно читает поддерживаемые форматы файлов."""
    corpus = {}
    supported_ext = {'.txt', '.html', '.htm', '.docx', '.odt'}
    
    for root, dirs, files in os.walk(input_dir):
        # Игнорируем скрытые папки (например, .git или временные папки Office ~$...)
        dirs[:] = [d for d in dirs if not d.startswith('.')]
        
        for file in files:
            if file.startswith('~$') or file.startswith('.'):
                continue
                
            ext = os.path.splitext(file)[1].lower()
            if ext not in supported_ext:
                continue
            
            full_path = os.path.join(root, file)
            # Относительный путь от входного каталога
            rel_path = os.path.relpath(full_path, start=input_dir).replace(os.sep, '/')
            
            try:
                if ext in {'.txt', '.html', '.htm'}:
                    content = read_txt_or_html(full_path)
                elif ext == '.docx':
                    content = read_docx(full_path)
                elif ext == '.odt':
                    content = read_odt(full_path)
                else:
                    continue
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

### 3. Команды запуска

Команды остаются идентичными первому этапу:

```bash
python src/vec_wordforms.py --input input --output output
python src/vec_lemmas.py --input input --output output
python src/vec_ngram.py --input input --output output
python src/vec_syntax.py --input input --output output
```

---

### 4. Методика независимой проверки

Чтобы убедиться, что данные считываются корректно, рекомендуется выполнить следующие тесты на небольшом контрольном наборе:

1. **Проверка полноты документов:**
   - Создайте структуру папок с файлами разных расширений (например, `input/folder1/a.txt`, `input/folder2/b.docx`).
   - Сравните количество ключей в итоговом JSON с количеством файлов в папке `input` (исключая скрытые).

2. **Проверка склеек и обрытков:**
   - Создайте `.docx` файл, где одно слово разделено жирным шрифтом посередине (например: **Прив**ет).
   - Создайте `.odt` файл с текстом внутри таблицы и текстом сразу после неё.
   - Запустите `vec_lemmas.py` и проверьте, что слово "Привет" считалось как один токен, а не как "Прив" и "ет", и что текст из таблицы не "слипся" с основным текстом.

3. **Проверка кодировок:**
   - Создайте `.txt` файл в кодировке `Windows-1251` с кириллицей.
   - Убедитесь, что в JSON-результатах нет "кракозябр" (символов вроде `Ã `), а леммы определены верно.

4. **Проверка HTML-очистки:**
   - Создайте `.html` файл с большим блоком `<style>` или `<script>`, содержащим слова, которых нет в основном тексте.
   - Убедитесь, что эти "технические" слова не попали в векторы документов.