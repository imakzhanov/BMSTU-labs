Для исправления критических ошибок в обработке ODT (ошибка типов), DOCX (разрывы слов в ячейках) и HTML (скрытые элементы), мы переписываем `src/utils.py`. 

Основное изменение в ODT: переход от проверки через `isinstance` к проверке `qname` и `nodeType`, так как в `odfpy` элементы часто представлены фабриками. В DOCX мы используем высокоуровневые свойства `.text`, которые корректно объединяют `run`-ы внутри одного абзаца. В HTML добавляем фильтрацию по атрибуту `hidden`.

### Исправленный `src/utils.py`

```python
import os
import re
import pymorphy3
import chardet
from bs4 import BeautifulSoup, NavigableString
from docx import Document
from odf import text, teletype, namespaces
from odf.opendocument import load
from odf.element import Element

morph = pymorphy3.MorphAnalyzer()
TEXTNS = namespaces.TEXTNS

def read_txt_or_html(path):
    """Декодирует файл и извлекает чистый текст из HTML или TXT."""
    with open(path, 'rb') as f:
        raw_data = f.read()
    
    detection = chardet.detect(raw_data)
    encoding = detection['encoding']
    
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
        
        # 2. Удаляем всё, что помечено как hidden (включая вложенные элементы)
        for hidden in soup.find_all(attrs={"hidden": True}):
            hidden.decompose()
        
        body = soup.body if soup.body else soup
        result = []
        
        # Обход для сохранения inline-цельности и разделения блоков
        for element in body.descendants:
            if isinstance(element, NavigableString):
                # Проверяем, что строка не находится внутри удаленного или служебного тега
                if not any(p.name in ['script', 'style'] for p in element.parents):
                    result.append(element.string)
            elif element.name in ['p', 'div', 'br', 'tr', 'li']:
                result.append('\n')
        
        text_raw = "".join([str(x) if x else "" for x in result])
        return re.sub(r'\n\s*\n+', '\n', text_raw).strip()
    
    return text_content

def read_docx(path):
    """Извлекает текст из DOCX, сохраняя порядок и целостность слов в ячейках."""
    doc = Document(path)
    full_text = []
    
    # Итерируемся по всем элементам тела документа (абзацы и таблицы)
    # Используем внутренний доступ к body для сохранения порядка
    for element in doc.element.body:
        if element.tag.endswith('p'):
            # paragraph.text автоматически объединяет run-ы без пробелов
            # Находим объект Paragraph по элементу
            from docx.text.paragraph import Paragraph
            p = Paragraph(element, doc)
            if p.text:
                full_text.append(p.text)
        elif element.tag.endswith('tbl'):
            from docx.table import Table
            t = Table(element, doc)
            table_content = []
            for row in t.rows:
                for cell in row.cells:
                    # Собираем текст всех абзацев внутри ячейки
                    cell_text = "\n".join(p.text for p in cell.paragraphs if p.text)
                    if cell_text:
                        table_content.append(cell_text)
            if table_content:
                full_text.append(" ".join(table_content))
                
    return "\n".join(full_text)

def read_odt(path):
    """Извлекает текст из ODT через проверку qname и nodeType."""
    odt_doc = load(path)
    
    def process_node(node):
        fragments = []
        # childNodes — список
        for child in node.childNodes:
            # 1. Текстовый узел (nodeType 3)
            if hasattr(child, 'nodeType') and child.nodeType == 3: # Node.TEXT_NODE
                fragments.append(child.data)
            # 2. Элемент (проверка на объект Element)
            elif isinstance(child, Element):
                qname = child.qname
                # Абзацы и заголовки
                if qname == (TEXTNS, "p") or qname == (TEXTNS, "h"):
                    res = process_node(child)
                    if res:
                        fragments.append("\n" + res + "\n")
                # Пробелы
                elif qname == (TEXTNS, "s"):
                    count = int(child.getAttribute("c") or 1)
                    fragments.append(" " * count)
                # Табуляция
                elif qname == (TEXTNS, "tab"):
                    fragments.append("\t")
                # Перенос строки
                elif qname == (TEXTNS, "line-break"):
                    fragments.append("\n")
                # Любой другой элемент (например, span) обходим рекурсивно
                else:
                    fragments.append(process_node(child))
        return "".join(fragments)

    content = process_node(odt_doc.text)
    # Схлопываем лишние переносы, сохраняя одиночные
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

### Контрольные проверки

Для проверки корректности работы обновите ваши тестовые файлы следующим образом:

1. **ODT-контроль:**
   - Создайте `.odt` с иерархией:
     - Заголовок (`text:h`): `heading`
     - Абзац (`text:p`): слово `alpha`, затем `text:s` (c="1"), затем слово `splitword` (разбитое через `span`), затем `text:s` (c="2"), затем слово `bravo`, затем `text:tab`, затем `charlie`.
     - Абзац (`text:p`): `delta`, затем `text:line-break`, затем `later`.
     - Абзац (`text:p`): `echo`.
   - **Ожидаемая строка:** `heading\nalpha splitword  bravo\tcharlie\ndelta\nlater\necho`

2. **DOCX-контроль:**
   - Создайте документ:
     - Абзац: `before`
     - Таблица: одна ячейка, внутри которой один абзац с двумя `run`-ами: **under** (жирный) и standing (обычный).
     - Абзац: `after`
   - **Ожидаемый результат:** `before\nunderstanding\nafter` (без пробела между under и standing).

3. **HTML-контроль:**
   - Создайте файл:
     ```html
     <html><body>
       <p>visible</p>
       <div hidden><span>hiddenword</span></div>
       <p>under<span>standing</span></p>
     </body></html>
     ```
   - **Ожидаемый результат:** `visible\nunderstanding` (без `hiddenword`).