#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Агент для обработки стопок текстовых файлов (версия 2).

Как он устроен — коротко:
  1. Ты пишешь просьбу обычными словами.
  2. Локальная модель Ollama только ВЫБИРАЕТ действие и его параметры (JSON).
  3. Python проверяет параметры и сам выполняет действие.
     Модель не может выполнить команду терминала или выйти за рабочую папку.
  4. Всё, что меняет файлы, сначала показывается и ждёт ответа «да».

Служебная папка ~/agent-world/.agent (создаётся сама):
  backups/      — копии файлов перед каждым изменением;
  trash/        — «корзина»: удалённые файлы попадают сюда;
  journal.log   — журнал всех изменений.

Запуск:  python3 agent.py
Справка внутри агента:  /помощь       Выход:  /bye
"""

import difflib
import fnmatch
import json
import os
import re
import shutil
import sys
import tempfile
import traceback
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

# readline даёт нормальное редактирование строки ввода: стрелки, история,
# корректное стирание русских букв. Без него Backspace по кириллице
# мог ломать ввод — отсюда была ошибка "'utf-8' codec can't decode byte".
try:
    import readline  # noqa: F401
except ImportError:
    pass

# Морфология русского языка: "весна" = "весной" = "весну".
# Если библиотека не установлена, агент всё равно работает,
# но поиск по формам слов будет грубым (по обрезанным окончаниям).
try:
    import pymorphy3

    MORPH = pymorphy3.MorphAnalyzer()
except Exception:
    MORPH = None


# ======================================================================
# НАСТРОЙКИ — это единственное место, которое обычно нужно менять
# ======================================================================

# Рабочая папка агента. Можно временно подменить при запуске:
#   AGENT_WORLD=~/agent-test python3 agent.py
WORKSPACE = Path(
    os.path.expanduser(os.environ.get("AGENT_WORLD", "~/agent-world"))
).absolute()

# Модель, которая выбирает действие (имя как в `ollama list`).
MODEL = "qwen2.5-local:3b"

# Модель для работы с текстом: пересказ, выписки, пакетная обработка.
# Можно поставить другую, например "qwen3-local:4b".
TEXT_MODEL = MODEL

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434/api/chat")

MAX_BYTES = 2_000_000   # файлы больше ~2 МБ не читаем
MAX_RESULTS = 50        # сколько совпадений поиска показывать на экране
MAX_SHOW_LINES = 200    # сколько строк файла показывать за раз
CHUNK_CHARS = 3000      # размер куска текста, который отдаём модели за раз
LLM_TIMEOUT = 600       # сколько секунд ждать ответа модели

SERVICE_NAME = ".agent"
SERVICE_DIR = WORKSPACE / SERVICE_NAME
BACKUP_DIR = SERVICE_DIR / "backups"
TRASH_DIR = SERVICE_DIR / "trash"
JOURNAL = SERVICE_DIR / "journal.log"

COLOR = sys.stdout.isatty()


# ======================================================================
# ИНСТРУКЦИЯ ДЛЯ МОДЕЛИ: какие действия существуют
# ======================================================================

INSTRUCTIONS = """
Ты выбираешь ОДНО действие для файлового помощника и возвращаешь только JSON-объект.
Пути пишутся относительно рабочей папки, например "vesna.txt" или "teksty/vesna.txt".

Действия и поля:
list_files: folder, recursive — показать файлы (recursive=true — вместе с подпапками).
read_file: name, start, end, last — показать файл или строки (last — последние N строк).
create_file: name, content — создать новый файл.
append_file: name, content — дописать текст в конец файла.
replace_text: name, old, new, all — заменить фрагмент (all=true — все совпадения).
insert_text: name, after_line, content — вставить текст после строки номер after_line (0 — в начало).
make_folder: name — создать папку.
copy: source, target — скопировать файл или папку.
move: source, target — переместить или переименовать файл или папку.
move_many: files, pattern, folder, target_folder — переложить несколько файлов в одну папку.
delete: name — удалить в корзину.
restore_deleted: name — вернуть из корзины.
list_backups: name — показать резервные копии файла.
restore_backup: name, number — вернуть файл из резервной копии (1 — самая свежая).
search: query, match, show, files, folder, save_to — найти текст.
  match: "forms" — любые формы слова (по умолчанию), "word" — точно это слово, "substring" — часть слова или точная фраза.
  show: "lines" — строки (по умолчанию), "paragraphs" — абзацы, "files" — только имена файлов.
summarize: name, instruction, save_to — кратко пересказать файл.
extract: what, files, folder, pattern, save_to — выписать из файлов нужные сведения с цитатами.
compare: first, second, explain — сравнить два файла (explain=true — объяснить различия словами).
batch: task, files, folder, pattern, out_folder — обработать моделью каждый файл, результаты в отдельные файлы.
help — показать справку.
none — непонятно, что делать, или не хватает сведений.

Правила:
- Не выдумывай имена файлов, текст, поисковые слова. Чего нет в просьбе — не указывай.
- Если просят пустой файл, content = "". Если текст не указан, тоже content = "".
- Слова "слово", "фраза", "совпадения", "файл" — служебные, не включай их в query.
- В query пиши только то, что надо найти, без кавычек.
- files — это список: ["a.txt", "b.txt"].
- Если не хватает обязательного поля, верни {"action": "none"}.

Примеры:
"покажи что в папке" -> {"action": "list_files"}
"покажи все файлы с подпапками" -> {"action": "list_files", "recursive": true}
"покажи vesna.txt" -> {"action": "read_file", "name": "vesna.txt"}
"покажи строки с 5 по 10 в rabota.txt" -> {"action": "read_file", "name": "rabota.txt", "start": 5, "end": 10}
"создай пустой файл rabota.txt" -> {"action": "create_file", "name": "rabota.txt", "content": ""}
"создай файл plan.txt с текстом: купить краску" -> {"action": "create_file", "name": "plan.txt", "content": "купить краску"}
"добавь в plan.txt строку позвонить мастеру" -> {"action": "append_file", "name": "plan.txt", "content": "позвонить мастеру"}
"в plan.txt замени понедельник на вторник" -> {"action": "replace_text", "name": "plan.txt", "old": "понедельник", "new": "вторник", "all": false}
"вставь после 2 строки в plan.txt: купить сетку" -> {"action": "insert_text", "name": "plan.txt", "after_line": 2, "content": "купить сетку"}
"создай папку zametki" -> {"action": "make_folder", "name": "zametki"}
"скопируй plan.txt в папку rezerv" -> {"action": "copy", "source": "plan.txt", "target": "rezerv/"}
"переименуй pachka в zima.txt" -> {"action": "move", "source": "pachka", "target": "zima.txt"}
"перенеси все txt файлы в папку teksty" -> {"action": "move_many", "pattern": "*.txt", "target_folder": "teksty"}
"удали plan.txt" -> {"action": "delete", "name": "plan.txt"}
"верни из корзины plan.txt" -> {"action": "restore_deleted", "name": "plan.txt"}
"найди слово снег" -> {"action": "search", "query": "снег", "match": "forms", "show": "lines"}
"покажи абзацы со словом весна" -> {"action": "search", "query": "весна", "match": "forms", "show": "paragraphs"}
"в каких файлах есть снег" -> {"action": "search", "query": "снег", "match": "forms", "show": "files"}
"найди точную фразу тает снег только в vesna.txt" -> {"action": "search", "query": "тает снег", "match": "substring", "files": ["vesna.txt"]}
"найди весна и сохрани в rezultat.txt" -> {"action": "search", "query": "весна", "match": "forms", "save_to": "rezultat.txt"}
"перескажи vesna.txt" -> {"action": "summarize", "name": "vesna.txt"}
"выпиши все задачи из plan.txt" -> {"action": "extract", "what": "задачи", "files": ["plan.txt"]}
"выпиши все цены из всех файлов" -> {"action": "extract", "what": "цены"}
"сравни a.txt и b.txt" -> {"action": "compare", "first": "a.txt", "second": "b.txt", "explain": false}
"исправь ошибки во всех файлах папки vhod и сохрани в ispravleno" -> {"action": "batch", "task": "исправь орфографические ошибки, верни исправленный текст", "folder": "vhod", "out_folder": "ispravleno"}
"что ты умеешь" -> {"action": "help"}
"""

HELP = """
Что я умею (пиши обычными словами):

  ПРОСМОТР
    покажи что в папке  /  покажи все файлы с подпапками
    покажи vesna.txt  /  покажи строки с 5 по 10 в rabota.txt  /  последние 5 строк plan.txt

  СОЗДАНИЕ И ПРАВКА (всегда спрошу «да/нет», перед правкой делаю копию)
    создай пустой файл rabota.txt
    создай файл plan.txt с текстом: купить краску
    добавь в plan.txt строку: позвонить мастеру
    в plan.txt замени «понедельник» на «вторник»   (все совпадения — допиши «везде»)
    вставь после 2 строки в plan.txt: купить сетку

  ПАПКИ И ПОРЯДОК
    создай папку zametki  /  скопируй plan.txt в папку rezerv
    переименуй pachka в zima.txt  /  перенеси все txt файлы в папку teksty
    удали plan.txt  (в корзину)  /  верни из корзины plan.txt
    покажи резервные копии plan.txt  /  восстанови plan.txt из копии

  ПОИСК (регистр не важен; по умолчанию — любые формы слова: весна = весной)
    найди слово снег  /  покажи абзацы со словом весна  /  в каких файлах есть снег
    найди точную фразу «тает снег» только в vesna.txt
    найди весна и сохрани в rezultat.txt

  РАБОТА С ТЕКСТОМ (через модель — проверяй результат)
    перескажи vesna.txt  /  выпиши все задачи из plan.txt  /  выпиши цены из всех файлов
    сравни a.txt и b.txt  /  сравни a.txt и b.txt и объясни различия
    исправь ошибки во всех файлах папки vhod и сохрани в ispravleno

  СЛУЖЕБНОЕ
    /помощь — эта справка;  /bye — выход;  Ctrl+C — прервать текущее действие.
    Если модель поняла неправильно, можно ввести действие сразу в JSON, например:
    {"action": "read_file", "name": "vesna.txt"}
"""


class AgentError(Exception):
    """Понятная ошибка для пользователя (без технического traceback)."""


# ======================================================================
# ПУТИ: всё строго внутри рабочей папки
# ======================================================================

def rel(path):
    """Путь относительно рабочей папки — для красивого вывода."""
    try:
        r = path.relative_to(WORKSPACE)
        return str(r) if str(r) != "." else "(рабочая папка)"
    except ValueError:
        return str(path)


def _parts(name):
    if not isinstance(name, str) or not name.strip():
        raise AgentError("Не указано имя файла или папки.")
    name = name.strip().strip("\"'«»“”")
    if "\\" in name or any(ord(c) < 32 for c in name):
        raise AgentError(f"Недопустимые символы в имени: {name!r}")
    if name.startswith("~"):
        name = os.path.expanduser(name)
    if name.startswith("/"):
        root = str(WORKSPACE)
        if name.rstrip("/") == root:
            return []
        if not name.startswith(root + "/"):
            raise AgentError(f"Можно работать только внутри {WORKSPACE}")
        name = name[len(root) + 1:]
    parts = [p for p in name.split("/") if p not in ("", ".")]
    if parts and parts[0] == WORKSPACE.name:     # модель иногда пишет "agent-world/x.txt"
        parts = parts[1:]
    if ".." in parts:
        raise AgentError("Переход в родительскую папку (..) запрещён.")
    if parts and parts[0] == SERVICE_NAME:
        raise AgentError("Служебная папка .agent закрыта для прямых команд.")
    return parts


def ws_path(name, allow_root=False):
    """Превращает имя из запроса в безопасный путь внутри рабочей папки."""
    parts = _parts(name)
    if not parts and not allow_root:
        raise AgentError("Нужно имя файла или папки, а не вся рабочая папка.")
    path = WORKSPACE
    for part in parts:
        path = path / part
        if path.is_symlink():
            raise AgentError(f"Символические ссылки запрещены: {rel(path)}")
    return path


def folder_path(name):
    """Папка; пустое имя = вся рабочая папка."""
    if name in (None, "", ".", "/"):
        return WORKSPACE
    path = ws_path(name, allow_root=True)
    if not path.is_dir():
        raise AgentError(f"Папка не найдена: {name}")
    return path


def existing_file(name):
    """Существующий обычный файл. Прощает забытое или лишнее «.txt»."""
    path = ws_path(name)
    if path.is_file():
        return path
    alternatives = []
    if path.suffix.lower() == ".txt":
        alternatives.append(path.with_suffix(""))
    else:
        alternatives.append(path.with_name(path.name + ".txt"))
    for alt in alternatives:
        if alt.is_file() and not alt.is_symlink():
            print(f"(Файл {rel(path)} не найден, беру {rel(alt)})")
            return alt
    if path.is_dir():
        raise AgentError(f"{rel(path)} — это папка, а нужен файл.")
    raise AgentError(f"Файл не найден: {rel(path)}")


def existing_item(name):
    path = ws_path(name)
    if path.exists():
        return path
    return existing_file(name)


def target_for(source, target):
    """Куда копировать/перемещать. «папка/» или существующая папка = внутрь неё."""
    if not isinstance(target, str) or not target.strip():
        raise AgentError("Не указано, куда.")
    dst = ws_path(target, allow_root=True)
    if target.strip().endswith("/") or dst.is_dir() or dst == WORKSPACE:
        dst = dst / source.name
    if dst.exists() or dst.is_symlink():
        raise AgentError(f"{rel(dst)} уже существует. Перезапись запрещена.")
    if source.is_dir() and (dst == source or source in dst.parents):
        raise AgentError("Нельзя положить папку внутрь самой себя.")
    return dst


# ======================================================================
# ЧТЕНИЕ, ЗАПИСЬ, КОПИИ, ЖУРНАЛ
# ======================================================================

def read_text(path):
    """Возвращает (текст, кодировка). Понимает UTF-8 и Windows-1251."""
    if path.stat().st_size > MAX_BYTES:
        raise AgentError(f"{rel(path)} слишком большой (больше {MAX_BYTES // 1_000_000} МБ).")
    data = path.read_bytes()
    if b"\x00" in data:
        raise AgentError(f"{rel(path)} похож на двоичный файл, а не на текст.")
    if data.startswith(b"\xef\xbb\xbf"):
        return data.decode("utf-8-sig"), "utf-8-sig"
    try:
        return data.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        return data.decode("cp1251"), "cp1251"


def write_atomic(path, text, encoding="utf-8"):
    """Записывает через временный файл: при сбое старый файл не портится."""
    try:
        data = text.encode(encoding)
    except UnicodeEncodeError:
        raise AgentError(f"Текст нельзя сохранить в кодировке {encoding} файла {rel(path)}.")
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-agent-")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        if path.exists():
            shutil.copymode(path, tmp)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def stamp():
    return datetime.now().strftime("%Y%m%d-%H%M%S-%f")


def make_backup(path):
    """Копия файла в .agent/backups/<путь файла>/<время>.bak"""
    folder = BACKUP_DIR / path.relative_to(WORKSPACE)
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / f"{stamp()}.bak"
    shutil.copy2(path, dest)
    return dest


def journal(action, result):
    SERVICE_DIR.mkdir(exist_ok=True)
    with JOURNAL.open("a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S}\t"
                f"{json.dumps(action, ensure_ascii=False)}\t{result}\n")


def unique_path(path):
    """rezultat.txt занят -> rezultat-2.txt и т.д."""
    if not path.exists():
        return path
    n = 2
    while True:
        cand = path.with_name(f"{path.stem}-{n}{path.suffix}")
        if not cand.exists():
            return cand
        n += 1


def save_result(save_to, text):
    if not save_to:
        return
    path = unique_path(ws_path(save_to))
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(path, text)
    print(f"\nРезультат сохранён в {rel(path)}")


def confirm(question="Выполнить?"):
    while True:
        try:
            answer = input(f"{question} (да/нет): ").strip().casefold()
        except EOFError:
            return False
        if answer in {"да", "д", "yes", "y"}:
            return True
        if answer in {"нет", "н", "no", "n", ""}:
            print("Отменено. Ничего не изменено.")
            return False
        print("Ответь «да» или «нет».")


def show_block(text, limit=30):
    lines = text.splitlines() or [""]
    for line in lines[:limit]:
        print(f"  │ {line}")
    if len(lines) > limit:
        print(f"  │ … ещё строк: {len(lines) - limit}")


def hl(text, spans):
    """Подсветка найденного в терминале."""
    if not COLOR or not spans:
        return text
    out, pos = [], 0
    for a, b in sorted(spans):
        if a < pos:
            continue
        out += [text[pos:a], "\033[1;33m", text[a:b], "\033[0m"]
        pos = b
    out.append(text[pos:])
    return "".join(out)


def to_int(value, field, default=None, minimum=0):
    if value in (None, ""):
        if default is None:
            raise AgentError(f"Не указано число: {field}")
        return default
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise AgentError(f"{field} должно быть числом, а не {value!r}")
    if number < minimum:
        raise AgentError(f"{field} не может быть меньше {minimum}")
    return number


def to_bool(value):
    if isinstance(value, str):
        return value.strip().casefold() in {"true", "да", "yes", "1"}
    return bool(value)


def as_list(value):
    if value in (None, "", []):
        return []
    if isinstance(value, str):
        return [v.strip() for v in value.split(",") if v.strip()]
    if isinstance(value, list):
        return [v for v in value if isinstance(v, str) and v.strip()]
    raise AgentError("Список файлов указан неправильно.")


def iter_entries(base, recursive):
    """Файлы и папки, без служебной .agent и временных файлов."""
    try:
        entries = sorted(base.iterdir(), key=lambda p: (not p.is_dir(), p.name.casefold()))
    except OSError as error:
        print(f"Не удалось открыть {rel(base)}: {error}")
        return
    for entry in entries:
        if base == WORKSPACE and entry.name == SERVICE_NAME:
            continue
        if entry.name.startswith(".tmp-agent-"):
            continue
        yield entry
        if recursive and entry.is_dir() and not entry.is_symlink():
            yield from iter_entries(entry, True)


def collect_files(files=None, folder=None, pattern=None, recursive=True, exclude=None):
    """Какие файлы обрабатывать: перечисленные, или все в папке (по шаблону)."""
    names = as_list(files)
    if names:
        return [existing_file(n) for n in names]
    base = folder_path(folder)
    result = []
    for entry in iter_entries(base, recursive):
        if entry.is_symlink() or not entry.is_file():
            continue
        if exclude and (entry == exclude or exclude in entry.parents):
            continue
        if pattern and not fnmatch.fnmatch(entry.name.casefold(), pattern.casefold()):
            continue
        result.append(entry)
    return result


# ======================================================================
# ПОИСК: подстрока, целое слово, формы слова
# ======================================================================

WORD_RE = re.compile(r"[^\W_]+(?:-[^\W_]+)*")
ENDINGS = sorted(
    "ами ями ого его ому ему ыми ими ой ей ий ый ая яя ое ее ую юю ов ев "
    "ах ях ам ям ом ем ою ею ы и а я о е у ю ь".split(), key=len, reverse=True)


def crude_stem(word):
    for end in ENDINGS:
        if word.endswith(end) and len(word) - len(end) >= 3:
            return word[: -len(end)]
    return word


@lru_cache(maxsize=200_000)
def lemmas(word):
    w = word.casefold().replace("ё", "е")
    if MORPH:
        return frozenset({p.normal_form.replace("ё", "е") for p in MORPH.parse(w)} | {w})
    return frozenset({crude_stem(w)})


def make_matcher(query, match):
    """Возвращает функцию: строка -> список (начало, конец) найденного."""
    query = query.strip().strip("\"'«»“”")
    if not query:
        raise AgentError("Не указано, что искать.")
    if match == "substring":
        rx = re.compile(re.escape(query), re.IGNORECASE)
        return lambda s: [m.span() for m in rx.finditer(s)]
    if match == "word":
        rx = re.compile(r"(?<!\w)" + re.escape(query) + r"(?!\w)", re.IGNORECASE)
        return lambda s: [m.span() for m in rx.finditer(s)]
    # forms: каждое слово запроса сравниваем по начальной форме
    q = [lemmas(w) for w in WORD_RE.findall(query)]
    if not q:
        raise AgentError("В запросе нет слов для поиска по формам.")

    def finder(s):
        tokens = [(m.start(), m.end(), lemmas(m.group())) for m in WORD_RE.finditer(s)]
        spans = []
        for i in range(len(tokens) - len(q) + 1):
            if all(q[k] & tokens[i + k][2] for k in range(len(q))):
                spans.append((tokens[i][0], tokens[i + len(q) - 1][1]))
        return spans
    return finder


def paragraphs(lines):
    """Абзацы = блоки строк между пустыми строками. -> (с какой строки, по какую, текст)"""
    result, start, buf = [], None, []
    for i, line in enumerate(lines, 1):
        if line.strip():
            if start is None:
                start = i
            buf.append(line)
        elif buf:
            result.append((start, i - 1, "\n".join(buf)))
            start, buf = None, []
    if buf:
        result.append((start, len(lines), "\n".join(buf)))
    return result


def do_search(a):
    match = a.get("match") or "forms"
    if match not in {"forms", "word", "substring"}:
        match = "forms"
    show = a.get("show") or "lines"
    if show not in {"lines", "paragraphs", "files"}:
        show = "lines"
    finder = make_matcher(a.get("query") or "", match)
    # Для поиска нужен список files, но модель иногда присылает name.
    # Поддерживаем оба варианта, чтобы не потерять ограничение файла.
    selected_files = a.get("files")
    if not selected_files and a.get("name"):
        selected_files = [a["name"]]

    files = collect_files(selected_files, a.get("folder"), a.get("pattern"))

    mode_name = {"forms": "любые формы слова", "word": "целое слово",
                 "substring": "точная фраза/часть слова"}[match]
    print(f"Ищу «{a.get('query')}» ({mode_name}) в файлах: {len(files)}")
    if match == "forms" and not MORPH:
        print("(pymorphy3 не установлен — формы слов определяются приблизительно)")

    plain, shown, found_files, skipped = [], 0, 0, []
    for path in files:
        try:
            text, _ = read_text(path)
        except (AgentError, OSError) as error:
            skipped.append(f"{rel(path)}: {error}")
            continue
        lines = text.splitlines()
        if show == "paragraphs":
            parts = [(f"абзац, строки {s}–{e}" if s != e else f"строка {s}", t)
                     for s, e, t in paragraphs(lines)]
        else:
            parts = [(f"строка {i}", line) for i, line in enumerate(lines, 1)]

        hits = [(label, t, finder(t)) for label, t in parts]
        hits = [h for h in hits if h[2]]
        if not hits:
            continue
        found_files += 1
        if show == "files":
            plain.append(f"{rel(path)} — совпадений: {sum(len(h[2]) for h in hits)}")
            print(plain[-1])
            continue
        for label, t, spans in hits:
            plain.append(f"\n{rel(path)}, {label}:\n{t}")
            if shown < MAX_RESULTS:
                print(f"\n{rel(path)}, {label}:")
                print(hl(t, spans))
            shown += 1

    if show != "files":
        print(f"\nНайдено фрагментов: {shown} в файлах: {found_files}.")
        if shown > MAX_RESULTS:
            print(f"На экране показаны первые {MAX_RESULTS}. Полностью — попроси сохранить в файл.")
    else:
        print(f"\nФайлов с совпадениями: {found_files}.")
    if skipped:
        print("Пропущены файлы:")
        for s in skipped:
            print("  -", s)
    if a.get("save_to"):
        header = f"Поиск «{a.get('query')}» ({mode_name}), {datetime.now():%d.%m.%Y %H:%M}\n"
        save_result(a["save_to"], header + "\n".join(plain) + "\n")


# ======================================================================
# ПРОСМОТР
# ======================================================================

def do_list(a):
    base = folder_path(a.get("folder"))
    recursive = to_bool(a.get("recursive", False))
    print(f"Содержимое: {rel(base)}")
    count = 0
    for entry in iter_entries(base, recursive):
        count += 1
        depth = len(entry.relative_to(base).parts) - 1
        indent = "    " * depth
        if entry.is_symlink():
            print(f"  {indent}{entry.name}  (ссылка — агент её не трогает)")
        elif entry.is_dir():
            print(f"  {indent}{entry.name}/")
        else:
            size = entry.stat().st_size
            size_txt = f"{size} Б" if size < 1024 else f"{size / 1024:.1f} КБ"
            print(f"  {indent}{entry.name}  ({size_txt})")
    if not count:
        print("  Папка пуста.")


def do_read(a):
    path = existing_file(a.get("name"))
    text, enc = read_text(path)
    lines = text.splitlines()
    total = len(lines)
    if a.get("last"):
        n = to_int(a.get("last"), "last", minimum=1)
        start, end = max(1, total - n + 1), total
    else:
        start = to_int(a.get("start"), "start", default=1, minimum=1)
        end = to_int(a.get("end"), "end", default=start + MAX_SHOW_LINES - 1, minimum=start)
    end = min(end, total, start + MAX_SHOW_LINES - 1)
    note = "" if enc.startswith("utf-8") else f", кодировка {enc}"
    print(f"{rel(path)} — всего строк: {total}{note}")
    if total == 0:
        print("  (файл пуст)")
        return
    width = len(str(end))
    for i in range(start, end + 1):
        print(f"{i:>{width}} │ {lines[i - 1]}")
    if end < total:
        print(f"… дальше ещё строк: {total - end}. Попроси: покажи строки с {end + 1} по {end + 50}")


# ======================================================================
# СОЗДАНИЕ И ПРАВКА ФАЙЛОВ
# ======================================================================

def do_create(a):
    path = ws_path(a.get("name"))
    if path.exists():
        raise AgentError(f"{rel(path)} уже существует. Перезапись запрещена — "
                         "используй «добавь в …» или «замени … на …».")
    content = a.get("content") or ""
    if not isinstance(content, str):
        raise AgentError("Текст файла указан неправильно.")
    print(f"Будет создан файл: {rel(path)}")
    if not path.parent.exists():
        print(f"Также будет создана папка: {rel(path.parent)}")
    if content:
        print("Текст:")
        show_block(content)
    else:
        print("Текст: (пустой файл)")
    if not confirm():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        f.write(content if not content or content.endswith("\n") else content + "\n")
    journal(a, "создан")
    print("Файл создан.")


def do_append(a):
    path = existing_file(a.get("name"))
    content = a.get("content")
    if not isinstance(content, str) or not content.strip():
        raise AgentError("Не указан текст, который нужно дописать.")
    text, enc = read_text(path)
    addition = ("" if not text or text.endswith("\n") else "\n") + content.rstrip("\n") + "\n"
    print(f"Файл: {rel(path)}")
    tail = text.splitlines()[-3:]
    if tail:
        print("Сейчас заканчивается так:")
        show_block("\n".join(tail))
    print("Будет добавлено в конец:")
    show_block(content)
    if not confirm():
        return
    backup = make_backup(path)
    write_atomic(path, text + addition, enc)
    journal(a, f"дописано, копия {backup.name}")
    print("Готово. Резервная копия сохранена.")


def do_replace(a):
    path = existing_file(a.get("name"))
    old, new = a.get("old"), a.get("new")
    if not isinstance(old, str) or not old:
        raise AgentError("Не указано, что заменить.")
    if not isinstance(new, str):
        new = ""
    replace_all = to_bool(a.get("all", False))
    text, enc = read_text(path)
    count = text.count(old)
    if count == 0:
        loose = len(re.findall(re.escape(old), text, re.IGNORECASE))
        hint = f" Без учёта регистра нашлось: {loose} — проверь большие/маленькие буквы." if loose else ""
        raise AgentError(f"«{old}» в {rel(path)} не найдено (замена учитывает регистр).{hint}")

    n = count if replace_all else 1
    print(f"Файл: {rel(path)}. Найдено: {count}, будет заменено: {n}.")
    if count > 1 and not replace_all:
        print("Заменю только ПЕРВОЕ совпадение. Чтобы заменить все — допиши «везде».")
    lines = text.splitlines()
    starts = [m.start() for m in re.finditer(re.escape(old), text)][:n]
    if "\n" in old or "\n" in new:
        print("Было:")
        show_block(old)
        print("Станет:")
        show_block(new)
    else:
        seen = set()
        for pos in starts[:10]:
            ln = text.count("\n", 0, pos) + 1
            if ln in seen:
                continue
            seen.add(ln)
            line = lines[ln - 1]
            after = line.replace(old, new) if replace_all else line.replace(old, new, 1)
            print(f"  строка {ln}")
            print(f"    было:   {line}")
            print(f"    станет: {after}")
        if len(starts) > 10:
            print(f"  … и ещё {len(starts) - 10}")
    if not confirm():
        return
    backup = make_backup(path)
    write_atomic(path, text.replace(old, new) if replace_all else text.replace(old, new, 1), enc)
    journal(a, f"заменено {n}, копия {backup.name}")
    print("Заменено. Резервная копия сохранена.")


def do_insert(a):
    path = existing_file(a.get("name"))
    content = a.get("content")
    if not isinstance(content, str) or not content.strip():
        raise AgentError("Не указан текст для вставки.")
    after = to_int(a.get("after_line"), "after_line", minimum=0)
    text, enc = read_text(path)
    lines = text.splitlines(keepends=True)
    if after > len(lines):
        raise AgentError(f"В файле всего строк: {len(lines)}.")
    if after and not lines[after - 1].endswith(("\n", "\r")):
        lines[after - 1] += "\n"
    new_lines = [l + "\n" for l in content.rstrip("\n").split("\n")]
    print(f"Файл: {rel(path)}. Вставка после строки {after}:")
    if after:
        print(f"  {after:>4} │ {lines[after - 1].rstrip()}")
    for l in new_lines:
        print(f"  {'+':>4} │ {l.rstrip()}")
    if after < len(lines):
        print(f"  {after + 1:>4} │ {lines[after].rstrip()}")
    if not confirm():
        return
    backup = make_backup(path)
    write_atomic(path, "".join(lines[:after] + new_lines + lines[after:]), enc)
    journal(a, f"вставлено, копия {backup.name}")
    print("Вставлено. Резервная копия сохранена.")


# ======================================================================
# ПАПКИ, КОПИРОВАНИЕ, ПЕРЕМЕЩЕНИЕ, КОРЗИНА, КОПИИ
# ======================================================================

def do_make_folder(a):
    path = ws_path(a.get("name"))
    if path.exists():
        raise AgentError(f"{rel(path)} уже существует.")
    print(f"Будет создана папка: {rel(path)}")
    if not confirm():
        return
    path.mkdir(parents=True)
    journal(a, "папка создана")
    print("Папка создана.")


def do_copy(a):
    src = existing_item(a.get("source"))
    dst = target_for(src, a.get("target"))
    print(f"Копировать: {rel(src)}  →  {rel(dst)}")
    if not confirm():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dst, symlinks=True)
    else:
        shutil.copy2(src, dst)
    journal(a, "скопировано")
    print("Скопировано.")


def do_move(a):
    src = existing_item(a.get("source"))
    dst = target_for(src, a.get("target"))
    print(f"Переместить/переименовать: {rel(src)}  →  {rel(dst)}")
    if not confirm():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))
    journal(a, "перемещено")
    print("Готово.")


def do_move_many(a):
    target = a.get("target_folder") or a.get("target")
    if not target:
        raise AgentError("Не указана папка, куда переложить файлы.")
    dst_dir = ws_path(target)
    if dst_dir.exists() and not dst_dir.is_dir():
        raise AgentError(f"{rel(dst_dir)} — это файл, а не папка.")
    sources = collect_files(a.get("files"), a.get("folder"), a.get("pattern"),
                            recursive=False, exclude=dst_dir)
    if not sources:
        raise AgentError("Подходящих файлов не найдено.")
    plan, conflicts = [], []
    for src in sources:
        dst = dst_dir / src.name
        (conflicts if dst.exists() else plan).append((src, dst))
    print("План (пока ничего не изменено):")
    if not dst_dir.exists():
        print(f"  создать папку {rel(dst_dir)}")
    for src, dst in plan:
        print(f"  {rel(src)}  →  {rel(dst)}")
    for src, dst in conflicts:
        print(f"  ПРОПУСК {rel(src)}: {rel(dst)} уже существует")
    if not plan or not confirm(f"Переложить файлов: {len(plan)}?"):
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    for src, dst in plan:
        shutil.move(str(src), str(dst))
    journal(a, f"перемещено файлов: {len(plan)}")
    print(f"Перемещено файлов: {len(plan)}.")


def do_delete(a):
    src = existing_item(a.get("name"))
    dest = TRASH_DIR / stamp() / src.relative_to(WORKSPACE)
    kind = "папку" if src.is_dir() else "файл"
    print(f"Удалить {kind} {rel(src)} в корзину агента (можно будет вернуть).")
    if not confirm():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dest))
    journal(a, f"в корзине: {dest.relative_to(SERVICE_DIR)}")
    print("Перемещено в корзину. Вернуть: «верни из корзины " + rel(src) + "»")


def do_restore_deleted(a):
    parts = _parts(a.get("name"))
    if not parts:
        raise AgentError("Укажи, что вернуть.")
    relpath = Path(*parts)
    found = sorted(TRASH_DIR.glob(f"*/{relpath}")) if TRASH_DIR.exists() else []
    if not found:
        raise AgentError(f"В корзине нет {relpath}.")
    src = found[-1]
    dst = WORKSPACE / relpath
    if dst.exists():
        raise AgentError(f"{relpath} уже существует — сначала переименуй его.")
    print(f"Вернуть из корзины: {relpath} (удалён {src.relative_to(TRASH_DIR).parts[0][:15]})")
    if not confirm():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))
    journal(a, "возвращено из корзины")
    print("Возвращено.")


def backups_of(path):
    folder = BACKUP_DIR / path.relative_to(WORKSPACE)
    return sorted(folder.glob("*.bak"), reverse=True) if folder.is_dir() else []


def nice_time(bak):
    try:
        return datetime.strptime(bak.stem, "%Y%m%d-%H%M%S-%f").strftime("%d.%m.%Y %H:%M:%S")
    except ValueError:
        return bak.stem


def do_list_backups(a):
    if a.get("name"):
        path = ws_path(a.get("name"))
        items = backups_of(path)
        if not items:
            print(f"Резервных копий {rel(path)} нет.")
            return
        print(f"Резервные копии {rel(path)} (1 — самая свежая):")
        for i, bak in enumerate(items, 1):
            print(f"  {i}. {nice_time(bak)}  ({bak.stat().st_size} Б)")
        return
    if not BACKUP_DIR.exists():
        print("Резервных копий пока нет.")
        return
    for folder in sorted({b.parent for b in BACKUP_DIR.rglob("*.bak")}):
        print(f"  {folder.relative_to(BACKUP_DIR)} — копий: {len(list(folder.glob('*.bak')))}")


def do_restore_backup(a):
    path = ws_path(a.get("name"))
    items = backups_of(path)
    if not items:
        raise AgentError(f"Резервных копий {rel(path)} нет.")
    number = to_int(a.get("number"), "number", default=1, minimum=1)
    if number > len(items):
        raise AgentError(f"Есть только копий: {len(items)}.")
    bak = items[number - 1]
    print(f"Вернуть {rel(path)} к копии от {nice_time(bak)}.")
    if path.exists():
        old, _ = read_text(path)
        new, _ = read_text(bak)
        diff = list(difflib.unified_diff(old.splitlines(), new.splitlines(),
                                         "сейчас", "станет", lineterm="", n=1))
        print("Изменения:" if diff else "Содержимое совпадает с текущим.")
        for line in diff[2:40]:
            print("  " + line)
        print("Текущая версия тоже будет сохранена в копиях.")
    if not confirm():
        return
    if path.exists():
        make_backup(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(path, bak.read_bytes().decode("latin-1"), "latin-1")  # байт в байт
    journal(a, f"восстановлено из {bak.name}")
    print("Восстановлено.")


# ======================================================================
# РАБОТА С ТЕКСТОМ ЧЕРЕЗ МОДЕЛЬ
# ======================================================================

def ask_model(messages, model, json_mode=False):
    body = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0 if json_mode else 0.2},
    }
    if json_mode:
        body["format"] = "json"
    request = Request(OLLAMA_URL, data=json.dumps(body).encode("utf-8"),
                      headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=LLM_TIMEOUT) as response:
            result = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        detail = error.read().decode("utf-8", "replace")
        raise AgentError(f"Ollama ответила ошибкой {error.code}: {detail}\n"
                         f"Проверь имя модели «{model}» командой: ollama list")
    except URLError as error:
        raise AgentError(f"Нет связи с Ollama ({error.reason}). "
                         "Проверь, что она запущена: ollama ps")
    content = result.get("message", {}).get("content", "")
    return re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()


TEXT_SYSTEM = ("Ты помощник по работе с текстами. Отвечай по-русски. "
               "Опирайся только на данный текст, ничего не выдумывай.")


def chunks(text, size=CHUNK_CHARS):
    """Режем длинный текст на куски по абзацам — модель видит кусок за раз."""
    parts, current = [], ""
    for para in re.split(r"(\n\s*\n)", text):
        if len(current) + len(para) > size and current.strip():
            parts.append(current)
            current = ""
        while len(para) > size:
            parts.append(para[:size])
            para = para[size:]
        current += para
    if current.strip():
        parts.append(current)
    return parts or [""]


def run_task_on_text(task, text, label):
    pieces = chunks(text)
    results = []
    for i, piece in enumerate(pieces, 1):
        if len(pieces) > 1:
            print(f"  {label}: часть {i} из {len(pieces)}…")
        results.append(ask_model([
            {"role": "system", "content": TEXT_SYSTEM},
            {"role": "user", "content": f"Задание: {task}\n\nТекст:\n{piece}"},
        ], TEXT_MODEL))
    return results


def do_summarize(a):
    path = existing_file(a.get("name"))
    text, _ = read_text(path)
    if not text.strip():
        raise AgentError("Файл пуст.")
    task = "Кратко перескажи текст." + (f" {a['instruction']}" if a.get("instruction") else "")
    print(f"Читаю {rel(path)} и прошу модель «{TEXT_MODEL}»… (может занять время)")
    parts = run_task_on_text(task, text, rel(path))
    summary = parts[0]
    if len(parts) > 1:
        print("  Собираю общий пересказ…")
        summary = ask_model([
            {"role": "system", "content": TEXT_SYSTEM},
            {"role": "user", "content": "Объедини пересказы частей одного текста в один краткий пересказ:\n\n"
                                        + "\n\n".join(parts)},
        ], TEXT_MODEL)
    print(f"\nПересказ {rel(path)} (составлен моделью — проверяй важное):\n")
    print(summary)
    save_result(a.get("save_to"), f"Пересказ {rel(path)}\n\n{summary}\n")


def norm(s):
    return re.sub(r"\s+", " ", s.replace("ё", "е")).strip().casefold().strip(".,;:!?\"'«»")


def do_extract(a):
    what = a.get("what")
    if not isinstance(what, str) or not what.strip():
        raise AgentError("Не указано, что выписать.")
    files = collect_files(a.get("files"), a.get("folder"), a.get("pattern"))
    if not files:
        raise AgentError("Подходящих файлов не найдено.")
    print(f"Выписываю «{what}» из файлов: {len(files)}. Модель: {TEXT_MODEL}")
    report = [f"Выписка: {what} ({datetime.now():%d.%m.%Y %H:%M})"]
    total = checked = 0
    for path in files:
        try:
            text, _ = read_text(path)
        except (AgentError, OSError) as error:
            print(f"  пропуск {rel(path)}: {error}")
            continue
        lines = text.splitlines()
        norm_lines = [norm(l) for l in lines]
        items = []
        for i, piece in enumerate(chunks(text), 1):
            print(f"  {rel(path)}: часть {i}…")
            raw = ask_model([
                {"role": "system", "content": TEXT_SYSTEM},
                {"role": "user", "content":
                    f"Найди в тексте: {what}.\n"
                    'Верни JSON: {"items": [{"quote": "точная цитата из текста", '
                    '"note": "коротко, что это"}]}. Если ничего нет — {"items": []}.\n'
                    "quote копируй из текста дословно.\n\nТекст:\n" + piece},
            ], TEXT_MODEL, json_mode=True)
            try:
                data = json.loads(raw)
                items += [x for x in data.get("items", []) if isinstance(x, dict) and x.get("quote")]
            except (json.JSONDecodeError, AttributeError):
                print(f"  (модель вернула неразборчивый ответ для части {i})")
        if not items:
            continue
        block = [f"\n== {rel(path)} =="]
        for item in items:
            quote = str(item.get("quote")).strip()
            q = norm(quote)
            line_no = next((n for n, l in enumerate(norm_lines, 1) if q[:40] and q[:40] in l), None)
            in_text = bool(q) and q in norm(text)
            total += 1
            if in_text and line_no:
                checked += 1
                mark = f"[проверено, строка {line_no}]"
            elif in_text:
                checked += 1
                mark = "[проверено]"
            else:
                mark = "[⚠ дословно в тексте не найдено — проверь]"
            note = f" — {item.get('note')}" if item.get("note") else ""
            block.append(f"• «{quote}»{note} {mark}")
        print("\n".join(block))
        report += block
    print(f"\nНайдено пунктов: {total}, из них цитаты подтверждены в тексте: {checked}.")
    save_result(a.get("save_to"), "\n".join(report) + "\n")


def do_compare(a):
    first, second = existing_file(a.get("first")), existing_file(a.get("second"))
    t1, _ = read_text(first)
    t2, _ = read_text(second)
    diff = list(difflib.unified_diff(t1.splitlines(), t2.splitlines(),
                                     rel(first), rel(second), lineterm="", n=1))
    if not diff:
        print("Файлы совпадают по тексту.")
        return
    print("Точные различия ( - только в первом,  + только во втором ):")
    for line in diff[:MAX_SHOW_LINES]:
        if COLOR and line.startswith("+") and not line.startswith("+++"):
            line = f"\033[32m{line}\033[0m"
        elif COLOR and line.startswith("-") and not line.startswith("---"):
            line = f"\033[31m{line}\033[0m"
        print(line)
    if len(diff) > MAX_SHOW_LINES:
        print(f"… ещё строк различий: {len(diff) - MAX_SHOW_LINES}")
    explanation = ""
    if to_bool(a.get("explain", False)):
        print("\nПрошу модель объяснить различия…")
        explanation = ask_model([
            {"role": "system", "content": TEXT_SYSTEM},
            {"role": "user", "content": "Вот различия двух текстов в формате diff "
             "(строки с - есть только в первом, с + только во втором). "
             "Объясни простыми словами, что изменилось:\n\n" + "\n".join(diff)[:6000]},
        ], TEXT_MODEL)
        print("\nОбъяснение модели:\n" + explanation)
    save_result(a.get("save_to"), "\n".join(diff) + ("\n\n" + explanation if explanation else "") + "\n")


def do_batch(a):
    task = a.get("task")
    if not isinstance(task, str) or not task.strip():
        raise AgentError("Не указано, что делать с файлами.")
    out_dir = ws_path(a.get("out_folder") or "results")
    if out_dir.exists() and not out_dir.is_dir():
        raise AgentError(f"{rel(out_dir)} — файл, а не папка.")
    files = collect_files(a.get("files"), a.get("folder"), a.get("pattern"), exclude=out_dir)
    if not files:
        raise AgentError("Подходящих файлов не найдено.")
    base = folder_path(a.get("folder")) if not as_list(a.get("files")) else WORKSPACE
    plan = []
    for src in files:
        name = "__".join(src.relative_to(base).with_suffix("").parts) + ".result.txt"
        plan.append((src, out_dir / name))
    print(f"Задание для модели: {task}")
    print(f"Файлов: {len(plan)}. Оригиналы НЕ меняются, результаты — в папку {rel(out_dir)}:")
    for src, dst in plan[:30]:
        print(f"  {rel(src)}  →  {rel(dst)}")
    if len(plan) > 30:
        print(f"  … и ещё {len(plan) - 30}")
    if not confirm("Начать обработку?"):
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    done = failed = 0
    for n, (src, dst) in enumerate(plan, 1):
        print(f"[{n}/{len(plan)}] {rel(src)}")
        try:
            text, _ = read_text(src)
            result = "\n\n".join(run_task_on_text(task, text, rel(src)))
            dst = unique_path(dst)
            write_atomic(dst, result.rstrip("\n") + "\n")
            journal({"action": "batch", "file": rel(src), "task": task}, f"готово → {rel(dst)}")
            done += 1
        except KeyboardInterrupt:
            print("Обработка прервана. Готовые файлы сохранены.")
            break
        except (AgentError, OSError) as error:
            journal({"action": "batch", "file": rel(src), "task": task}, f"ошибка: {error}")
            print(f"  ошибка: {error}")
            failed += 1
    print(f"\nГотово: {done}, с ошибками: {failed}. Результаты в {rel(out_dir)}. Журнал: .agent/journal.log")


# ======================================================================
# ВЫБОР ДЕЙСТВИЯ И ГЛАВНЫЙ ЦИКЛ
# ======================================================================

ACTIONS = {
    "list_files": do_list, "read_file": do_read,
    "create_file": do_create, "append_file": do_append,
    "replace_text": do_replace, "insert_text": do_insert,
    "make_folder": do_make_folder, "copy": do_copy, "move": do_move,
    "move_many": do_move_many, "delete": do_delete,
    "restore_deleted": do_restore_deleted, "list_backups": do_list_backups,
    "restore_backup": do_restore_backup, "search": do_search,
    "summarize": do_summarize, "extract": do_extract,
    "compare": do_compare, "batch": do_batch,
    "help": lambda a: print(HELP),
}

# Старые и похожие названия, которые может вернуть модель.
ALIASES = {
    "search_text": "search", "delete_file": "delete", "copy_file": "copy",
    "move_file": "move", "rename": "move", "rename_file": "move",
    "list": "list_files", "read": "read_file", "show_file": "read_file",
    "create": "create_file", "append": "append_file", "replace": "replace_text",
    "insert": "insert_text", "mkdir": "make_folder", "create_folder": "make_folder",
    "summary": "summarize",
}


def choose_action(text):
    content = ask_model([
        {"role": "system", "content": INSTRUCTIONS},
        {"role": "user", "content": text},
    ], MODEL, json_mode=True)
    try:
        action = json.loads(content)
    except json.JSONDecodeError:
        raise AgentError(f"Модель вернула не JSON: {content[:200]!r}")
    if not isinstance(action, dict):
        raise AgentError("Модель вернула не JSON-объект.")
    return action


def run(action):
    kind = str(action.get("action", "none")).strip()
    kind = ALIASES.get(kind, kind)
    action["action"] = kind
    func = ACTIONS.get(kind)
    if func is None:
        print("Не понял, что сделать. Переформулируй или набери /помощь.")
        return
    func(action)


def main():
    if WORKSPACE.is_symlink() or not WORKSPACE.is_dir():
        print(f"Рабочая папка отсутствует или является ссылкой: {WORKSPACE}")
        print(f"Создай её командой:  mkdir -p {WORKSPACE}")
        return
    SERVICE_DIR.mkdir(exist_ok=True)
    print(f"Рабочая папка: {WORKSPACE}")
    print(f"Модель: {MODEL}" + (f", для текстов: {TEXT_MODEL}" if TEXT_MODEL != MODEL else ""))
    print("Поиск по формам слов: " + ("pymorphy3 подключён" if MORPH else
                                       "приблизительный (pymorphy3 не установлен)"))
    print("Справка: /помощь   Выход: /bye")

    while True:
        try:
            text = input("\nТы: ").strip()
        except UnicodeDecodeError:
            print("Не удалось прочитать ввод (сломанная кодировка). Набери ещё раз.")
            continue
        except (EOFError, KeyboardInterrupt):
            print("\nАгент остановлен.")
            break
        if text.casefold() in {"/bye", "/выход", "выход"}:
            break
        if text.casefold() in {"/help", "/помощь", "помощь", "/?"}:
            print(HELP)
            continue
        if not text:
            continue
        try:
            if text.startswith("{"):
                action = json.loads(text)          # ручной ввод действия
            else:
                print("…думаю")
                action = choose_action(text)
            print("Выбрано:", json.dumps(action, ensure_ascii=False))
            run(action)
        except AgentError as error:
            print(f"Не выполнено: {error}")
        except json.JSONDecodeError as error:
            print(f"Неправильный JSON: {error}")
        except KeyboardInterrupt:
            print("\nДействие прервано.")
        except Exception as error:
            print(f"Ошибка: {error}")
            traceback.print_exc()


if __name__ == "__main__":
    main()
