"""Декларус: интерфейс постоянных заданий. Обработку выполняет worker."""

import json
import os
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
for module_dir in (ROOT / "ui", ROOT / "mvp"):
    if str(module_dir) not in sys.path:
        sys.path.insert(0, str(module_dir))

from job_store import ACTIVE, STAGES, JobStore
from tnved_search import TOP_K
from xlsx_export import export_result_xlsx

OUTPUT_DIR = Path(os.getenv("DECLARUS_OUTPUT_DIR", str(ROOT / "ui" / "output")))
XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
DOCUMENT_TYPES = {
    "packing_list": "Упаковочный лист",
    "commercial_invoice": "Коммерческий инвойс",
}
STAGE_NAMES = {
    "processing_ocr": "Распознавание текста",
    "processing_qwen": "Извлечение данных",
    "saving": "Подготовка и сохранение Excel",
}

st.set_page_config(
    page_title="Декларус: ИИ-ассистент для заполнения таможенных деклараций",
    layout="centered",
)

# Локализация стандартного загрузчика Streamlit 1.50.
st.markdown("""
<style>
[data-testid="stFileUploaderDropzoneInstructions"] > div > span {font-size:0;}
[data-testid="stFileUploaderDropzoneInstructions"] > div > span:first-child::after {
    content:"Перетащите файл сюда"; font-size:1rem;
}
[data-testid="stFileUploaderDropzoneInstructions"] > div > span:last-child::after {
    content:"До 10 МБ на файл · WEBP, PNG, JPG, JPEG, PDF"; font-size:0.875rem;
}
[data-testid="stFileUploaderDropzone"] button {font-size:0;}
[data-testid="stFileUploaderDropzone"] button::after {content:"Выбрать файл"; font-size:0.875rem;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_store(output_dir):
    """Объект хранит только пути; SQLite-соединения не разделяются между сессиями."""
    return JobStore(output_dir)


store = get_store(str(OUTPUT_DIR.resolve()))


def duration_text(seconds):
    seconds = max(0, int(seconds))
    return f"{seconds // 60} мин {seconds % 60:02d} с"


def new_document():
    """Очистить выбор в этой вкладке, не удаляя предыдущее задание."""
    st.query_params.pop("job_id", None)
    st.session_state["upload_generation"] = st.session_state.get("upload_generation", 0) + 1
    st.session_state.pop("upload_error", None)


def capture_upload(widget_key):
    """on_change срабатывает при выборе файла, но не при обычной перерисовке."""
    uploaded = st.session_state.get(widget_key)
    if uploaded is None:
        return
    try:
        # Сохраняем настройки модели, но никогда не API-ключ в базе задания.
        settings = {
            "model": os.getenv("YANDEX_MODEL", "qwen3.6-35b-a3b"),
            "max_output_tokens": int(os.getenv("MAX_OUTPUT_TOKENS", "40000")),
            "background_timeout_seconds": int(os.getenv("BACKGROUND_TIMEOUT_SECONDS", "3600")),
            "max_pages": 10,
            "document_type": st.session_state["document_type"],
        }
        job = store.create(uploaded.name, uploaded.getvalue(), settings)
        st.query_params["job_id"] = job["job_id"]
        st.session_state.pop("upload_error", None)
    except Exception as error:
        st.session_state["upload_error"] = str(error)


def show_result_table(result):
    rows = []
    documents = result.get("documents", []) or []
    if isinstance(documents, dict):
        documents = [documents]
    for document in documents:
        for index, item in enumerate(document.get("items", []) or [], 1):
            row = {"Документ": document.get("document_id", ""), "Позиция": index}
            for label, field in item.items():
                title = "Выбранный код ТН ВЭД" if label == "selected_tnved_code" else label
                row[title] = field.get("value") if isinstance(field, dict) else field
                if isinstance(field, dict) and field.get("unit"):
                    row[f"{label}: единица"] = field["unit"]
            rows.append(row)
    if rows:
        st.dataframe(rows, width="stretch", hide_index=True)
    st.caption("Реквизиты, товары и итоги доступны в Excel.")


def render_status(job):
    """И этапы, и время берутся из SQLite, независимо от памяти сессии."""
    status = job["status"]
    stage_names = STAGE_NAMES
    if job["settings"].get("tnved_lookup"):
        stage_names = {**STAGE_NAMES, "saving": "Подбор кодов ТН ВЭД и подготовка Excel"}
    end = job["finished_at"] or time.time()
    total = duration_text(end - job["started_at"]) if job["started_at"] else None
    if status == "queued":
        label, state = "Ожидает обработки", "running"
    elif status == "completed":
        label, state = f"Обработка завершена · Всего: {total}", "complete"
    elif status == "failed":
        label = "Обработка завершилась ошибкой" + (f" · Прошло: {total}" if total else "")
        state = "error"
    else:
        label, state = f"{stage_names[status]} · Прошло: {total}", "running"
    with st.status(label, state=state, expanded=True):
        for stage in STAGES:
            timing = job["stage_times"].get(stage)
            if not timing:
                continue
            if timing["finished_at"]:
                seconds = timing["finished_at"] - timing["started_at"]
                cumulative = timing["finished_at"] - job["started_at"]
                st.write(f"✓ {stage_names[stage]}: {duration_text(seconds)}. "
                         f"Всего прошло: {duration_text(cumulative)}.")
            elif status == "failed":
                st.write(f"{stage_names[stage]}: этап не завершён.")
            else:
                st.write(f"{stage_names[stage]}… Прошло: "
                         f"{duration_text(time.time() - timing['started_at'])}.")
        if status == "queued":
            st.write("Задание сохранено. Worker обрабатывает документы по очереди.")
        if status == "failed":
            st.error(job["error_message"] or "Не удалось выполнить задание")


def dismiss_tnved_dialog():
    st.session_state.pop("tnved_dialog_job", None)


@st.dialog("Подбор кодов ТН ВЭД", on_dismiss=dismiss_tnved_dialog)
def ask_tnved_lookup(job_id):
    st.write("Нужно ли подобрать коды ТН ВЭД для товарных позиций?")
    yes, no = st.columns(2)
    if yes.button("Да, подобрать", key=f"tnved-yes-{job_id}", type="primary"):
        store.enqueue(job_id, tnved_lookup=True)
        dismiss_tnved_dialog()
        st.rerun()
    if no.button("Нет, только Excel", key=f"tnved-no-{job_id}"):
        store.enqueue(job_id, tnved_lookup=False)
        dismiss_tnved_dialog()
        st.rerun()


def show_tnved_candidates(search, job_id):
    st.subheader("Кандидаты ТН ВЭД")
    st.caption("Показатель от −1 до 1 означает косинусное сходство описаний. "
               "Классификацию товара следует проверить отдельно.")
    positions = search["positions"]
    reviewed = search.get("reviewed") is True
    selections = {}
    if not positions:
        st.info("В документе нет распознанных товарных позиций.")
    for row in positions:
        document_index, item_index = row["document_index"], row["item_index"]
        with st.container(border=True):
            st.markdown(f"**Документ {document_index} · позиция {item_index}**")
            if row["description"]:
                st.text(row["description"])
            else:
                st.info("Описание отсутствует. Подбор для этой позиции недоступен.")
            if row["article"]:
                st.text(f"Артикул: {row['article']}")
            if row["printed_hs_code"]:
                st.text(f"Код HS из документа: {row['printed_hs_code']}")
            candidates = row["candidates"][:TOP_K]
            if candidates:
                st.dataframe(candidates, hide_index=True, width="stretch", column_config={
                    "code": "Код ТН ВЭД",
                    "description": st.column_config.TextColumn("Расшифровка", width="large"),
                    "similarity": st.column_config.NumberColumn("Сходство E5", format="%.3f"),
                    "source_url": st.column_config.LinkColumn("Источник", display_text="ЕЭК"),
                })
            if not reviewed:
                codes = [candidate["code"] for candidate in candidates]
                code = st.selectbox(
                    "Выбранный код ТН ВЭД", ["", *codes],
                    format_func=lambda value: value or "Оставить без кода",
                    key=f"tnved-choice-{job_id}-{document_index}-{item_index}",
                    disabled=not candidates,
                )
                selections[(document_index, item_index)] = code or None
    return selections


def show_job_panel(job_id, was_active):
    job = store.get(job_id)
    if not job:
        st.error("Задание не найдено")
        return
    # Полная перерисовка после завершения отключит таймер фрагмента.
    if was_active and job["status"] not in ACTIVE:
        st.rerun()
    if job["status"] == "uploaded":
        st.info("Файл сохранён. Нажмите «Начать обработку».")
        return
    render_status(job)
    if job["status"] == "completed":
        try:
            result = json.loads(Path(job["result_path"]).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            st.error("Не удалось прочитать сохранённый результат. Проверьте папку output.")
            return
        if job["settings"].get("tnved_lookup"):
            search = result.get("tnved_search")
            if not isinstance(search, dict):
                st.error("Сохранённые кандидаты ТН ВЭД недоступны.")
                return
            selections = show_tnved_candidates(search, job_id)
            if search.get("reviewed") is not True:
                if st.button("Подтвердить и открыть Excel", type="primary", key=f"show-result-{job_id}"):
                    try:
                        store.confirm_tnved(job_id, selections, exporter=export_result_xlsx)
                    except (OSError, ValueError) as error:
                        st.error(f"Не удалось сохранить выбор: {error}")
                    else:
                        st.rerun()
                return
        try:
            excel = Path(job["excel_path"]).read_bytes()
        except OSError:
            st.error("Не удалось прочитать сохранённый Excel. Проверьте папку output.")
            return
        st.subheader("Результат")
        show_result_table(result)
        st.download_button("Скачать Excel (.xlsx)", data=excel,
                           file_name=Path(job["excel_path"]).name, mime=XLSX_MIME,
                           key=f"download-{job_id}")


@st.cache_data(show_spinner=False)
def legacy_excel(result, raw_text, details):
    """Старые JSON остаются доступными без повторного обращения к модели."""
    with tempfile.TemporaryDirectory(prefix="declarus-excel-") as tmp:
        path = export_result_xlsx(result, Path(tmp) / "result.xlsx",
                                  include_raw_text=raw_text, include_details=details)
        return path.read_bytes()


with st.sidebar:
    st.title("Декларус")
    selected_page = st.radio("Навигация", ["Новая обработка", "История"], key="navigation")
    st.divider()
    st.success("Сервис доступен")


def open_job(job_id):
    st.query_params["job_id"] = job_id
    st.session_state["navigation"] = "Новая обработка"


if selected_page == "Новая обработка":
    st.title("Распознавание документов")
    job_id = st.query_params.get("job_id")
    if not job_id:
        document_type = st.radio(
            "Тип документа",
            list(DOCUMENT_TYPES),
            format_func=DOCUMENT_TYPES.__getitem__,
            horizontal=True,
            key="document_type",
        )
        st.caption(
            f"Загрузите {DOCUMENT_TYPES[document_type].lower()} "
            "— сервис подготовит Excel-файл с распознанными данными"
        )
        key = f"document-upload-{st.session_state.get('upload_generation', 0)}"
        st.file_uploader("Перетащите файл сюда", type=["webp", "png", "jpg", "jpeg", "pdf"],
                         accept_multiple_files=False, key=key,
                         on_change=capture_upload, args=(key,))
        if st.session_state.get("upload_error"):
            st.error(st.session_state.upload_error)
        else:
            st.info("Выберите файл")
    else:
        job = store.get(job_id)
        st.button("Новый документ", on_click=new_document)
        if not job:
            st.error("Задание не найдено. Проверьте ссылку или откройте задание из истории.")
        else:
            st.success(f"Документ «{job['original_name']}» уже загружен")
            st.caption(DOCUMENT_TYPES[job["settings"].get("document_type", "packing_list")])
            st.caption(f"Размер: {job['source_size'] / 1024:.1f} КБ")
            if job["status"] == "uploaded":
                if st.button("Начать обработку", type="primary"):
                    st.session_state["tnved_dialog_job"] = job_id
                if st.session_state.get("tnved_dialog_job") == job_id:
                    ask_tnved_lookup(job_id)
            elif job["status"] == "failed":
                st.caption("Повтор создаст новое задание и может выполнить новый платный запрос к Yandex.")
                if st.button("Повторить обработку"):
                    try:
                        repeated = store.retry(job_id)
                        store.enqueue(repeated["job_id"])
                        st.query_params["job_id"] = repeated["job_id"]
                        st.rerun()
                    except (OSError, ValueError) as error:
                        st.error(f"Не удалось повторить обработку: {error}")
            was_active = job["status"] in ACTIVE
            panel = st.fragment(run_every=2 if was_active else None)(show_job_panel)
            panel(job_id, was_active)

else:
    st.title("История загрузок")
    jobs = store.list_jobs()
    labels = {"uploaded": "Файл загружен", "queued": "В очереди", "completed": "Готово", "failed": "Ошибка", **STAGE_NAMES}
    for job in jobs:
        with st.container(border=True):
            st.text(job["original_name"])
            st.caption(DOCUMENT_TYPES[job["settings"].get("document_type", "packing_list")])
            st.caption(datetime.fromtimestamp(job["created_at"]).strftime("%d.%m.%Y %H:%M"))
            st.write(labels[job["status"]])
            st.button("Открыть задание", key=f"open-{job['job_id']}",
                      on_click=open_job, args=(job["job_id"],))
    known_results = {Path(job["result_path"]).resolve() for job in jobs}
    legacy_count = 0
    for path in sorted(OUTPUT_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        if path.resolve() in known_results:
            continue
        try:
            result = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(result, dict):
                continue
        except (OSError, ValueError):
            continue
        legacy_count += 1
        with st.container(border=True):
            st.text(path.with_suffix(".xlsx").name)
            st.caption("Ранее сохранённый результат. Длительность не записана.")
            try:
                excel = legacy_excel(result,
                    os.getenv("XLSX_INCLUDE_RAW_TEXT", "false").lower() in {"1", "true", "yes"},
                    os.getenv("XLSX_INCLUDE_DETAILS", "false").lower() in {"1", "true", "yes"})
                st.download_button("Скачать Excel (.xlsx)", data=excel,
                                   file_name=path.with_suffix(".xlsx").name, mime=XLSX_MIME,
                                   key=f"legacy-{path.name}")
            except Exception as error:
                st.error(f"Не удалось подготовить Excel: {error}")
    if not jobs and not legacy_count:
        st.info("История пока пуста")
