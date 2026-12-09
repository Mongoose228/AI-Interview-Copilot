"""Lesson mode: materials, Ukrainian STT helpers, the lesson transcript and the hotkey."""

import asyncio
import os
import time
import uuid

import httpx
import openai
import pytest

from interview_copilot.config import config
from interview_copilot.materials import (
    MaterialsLibrary,
    estimate_tokens,
    read_material,
    render_materials,
)
from interview_copilot.materials.loader import MaterialFile, MaterialSection
from interview_copilot.models import SpeechPhrase, SuggestionStatus, Transcript
from interview_copilot.pipeline import InterviewPipeline
from interview_copilot.pipeline.lesson import LessonTranscript
from interview_copilot.stt.hallucinations import is_hallucination
from interview_copilot.stt.keyterms import build_initial_prompt, extract_keyterms
from interview_copilot.suggestion.lesson_prompt import (
    NOT_IN_MATERIALS,
    build_lesson_system_prompt,
    build_lesson_user_prompt,
)
from tests.fakes import (
    FakeAudioCapture,
    FakeProfileManager,
    FakeSuggester,
    FakeVAD,
    FakeWhisperEngine,
)

# --- materials -----------------------------------------------------------------


def _pdf_bytes(page_texts: list[str]) -> bytes:
    """A minimal PDF; an empty string makes a page without text (like a scan)."""
    objects = ["<< /Type /Catalog /Pages 2 0 R >>", None]
    kids = []
    font_id = 3
    objects.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for text in page_texts:
        content = f"BT /F1 12 Tf 20 200 Td ({text}) Tj ET" if text else ""
        objects.append(f"<< /Length {len(content)} >>\nstream\n{content}\nendstream")
        content_id = len(objects)
        objects.append(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] "
            f"/Contents {content_id} 0 R /Resources << /Font << /F1 {font_id} 0 R >> >> >>"
        )
        kids.append(f"{len(objects)} 0 R")
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"
    out = b"%PDF-1.4\n"
    offsets = []
    for i, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{body}\nendobj\n".encode("latin-1")
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    trailer = f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
    out += f"{trailer}startxref\n{xref}\n%%EOF\n".encode()
    return out


def test_markdown_is_split_by_headings(tmp_path):
    path = tmp_path / "konspekt.md"
    path.write_text("Вступ.\n\n# Тема 1. Закон Ома\nI = U / R.\n## Приклад\nU = 2 В.", "utf-8")
    material = read_material(path)
    assert [s.location for s in material.sections] == ["", "Тема 1. Закон Ома", "Приклад"]
    assert "I = U / R." in material.sections[1].text


def test_txt_falls_back_to_cp1251(tmp_path):
    path = tmp_path / "old.txt"
    path.write_bytes("Закон Ома — основа електротехніки".encode("cp1251"))
    assert read_material(path).sections[0].text == "Закон Ома — основа електротехніки"


def test_docx_sections_and_tables(tmp_path):
    import docx

    document = docx.Document()
    document.add_paragraph("Вступний текст.")
    document.add_heading("Тема 2. Потужність", level=1)
    document.add_paragraph("P = U · I")
    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Величина"
    table.rows[0].cells[1].text = "Одиниця"
    path = tmp_path / "lecture.docx"
    document.save(path)

    material = read_material(path)
    assert [s.location for s in material.sections] == ["", "Тема 2. Потужність"]
    assert "Величина | Одиниця" in material.sections[1].text


def test_pdf_pages_and_scan_warning(tmp_path):
    path = tmp_path / "book.pdf"
    path.write_bytes(_pdf_bytes(["Ohm law: current equals voltage over resistance", ""]))
    material = read_material(path)
    assert [s.location for s in material.sections] == ["с. 1"]
    assert "Ohm law" in material.sections[0].text
    assert "страниц без текста: 1" in material.warning

    scan = tmp_path / "scan.pdf"
    scan.write_bytes(_pdf_bytes([""]))
    assert read_material(scan).sections == ()
    assert "нет текстового слоя" in read_material(scan).warning


def test_library_caches_extracted_text(tmp_path, monkeypatch):
    from interview_copilot.materials import library as library_mod

    (tmp_path / "a.md").write_text("# Тема\nтекст", "utf-8")
    (tmp_path / "notes.xlsx").write_bytes(b"x")
    reads = []
    real_read = library_mod.read_material
    monkeypatch.setattr(
        library_mod, "read_material", lambda p, n: reads.append(n) or real_read(p, n)
    )
    lib = MaterialsLibrary(tmp_path)

    first = lib.load()
    second = lib.load()
    assert reads == ["a.md"]  # second load came from the cache
    assert first.files == second.files
    assert first.skipped == ("notes.xlsx",)

    path = tmp_path / "a.md"
    path.write_text("# Тема\nновий текст", "utf-8")
    os.utime(path, ns=(time.time_ns(), time.time_ns() + 10_000_000))
    assert "новий" in lib.load().text
    assert reads == ["a.md", "a.md"]


def test_library_add_files_renames_on_clash(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "lecture.md").write_text("x", "utf-8")
    (src / "image.png").write_bytes(b"x")
    lib = MaterialsLibrary(tmp_path / "materials")
    assert lib.add_files([src / "lecture.md", src / "image.png"]) == ["lecture.md"]
    assert lib.add_files([src / "lecture.md"]) == ["lecture (2).md"]


def test_render_respects_budget_and_marks_sources():
    files = [
        MaterialFile("a.pdf", (MaterialSection("a.pdf", "с. 1", "текст " * 50),)),
        MaterialFile("b.md", (MaterialSection("b.md", "", "текст " * 500),)),
    ]
    full = render_materials(files, 100_000)
    assert "[Джерело: a.pdf, с. 1]" in full.text and "[Джерело: b.md]" in full.text
    assert not full.truncated and full.files_included == 2

    small = render_materials(files, estimate_tokens(full.text) // 3)
    assert small.truncated
    assert small.files_included == 1 and small.files_total == 2
    assert "[Джерело: b.md]" not in small.text


def test_cyrillic_costs_more_tokens_than_latin():
    assert estimate_tokens("а" * 100) > estimate_tokens("a" * 100)


# --- Ukrainian STT helpers -----------------------------------------------------


@pytest.mark.parametrize(
    "text",
    ["Дякую за перегляд!", "Субтитри створювала спільнота Amara.org", "...", ""],
)
def test_ukrainian_hallucinations_are_dropped(text):
    assert is_hallucination(text, "uk")


def test_real_ukrainian_speech_is_kept():
    assert not is_hallucination("Дякую, а тепер скажіть, що таке опір?", "uk")
    # Russian credits are not filtered for English audio.
    assert not is_hallucination("субтитры", "en")


def test_ukrainian_keyterms_pick_names_and_abbreviations():
    text = "Тема 3. Закон Ома.\nЗакон встановив Георг Ом. ЕРС джерела. Код на Python."
    terms = extract_keyterms(text, language="uk")
    assert {"Ома", "Ом", "ЕРС", "Python"} <= set(terms)
    assert "Закон" not in terms and "Тема" not in terms  # sentence starts
    assert build_initial_prompt(text, language="uk").startswith("Урок українською мовою.")


def test_lesson_mode_config(monkeypatch):
    monkeypatch.setattr(config, "APP_MODE", "lesson")
    assert config.stt_language == "uk"
    assert config.whisper_model == config.LESSON_WHISPER_MODEL
    assert not config.dual_path_enabled and not config.partials_enabled
    assert config.llm_model == config.LESSON_OPENROUTER_MODEL
    monkeypatch.setattr(config, "APP_MODE", "interview")
    assert config.stt_language == "en" and config.whisper_model == config.WHISPER_MODEL


# --- prompt / OpenRouter --------------------------------------------------------


def test_lesson_prompts():
    system = build_lesson_system_prompt("[Джерело: a.md]\nI = U / R")
    assert "ЛИШЕ на основі матеріалів" in system and NOT_IN_MATERIALS in system
    assert "[Джерело: a.md]" in system
    user = build_lesson_user_prompt("Що таке опір?", [("Хто такий Ом?", "Фізик.")], window_s=45)
    assert "останні 45 с" in user
    assert 'Відповідь: "Фізик."' in user
    assert user.index("Хто такий Ом?") < user.index("Що таке опір?")


def test_free_model_rate_limit_message():
    from interview_copilot.suggestion.openrouter import _describe_error

    request = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    response = httpx.Response(429, request=request, headers={"X-RateLimit-Reset": "0"})
    error = openai.RateLimitError("limit", response=response, body=None)
    message = _describe_error(error, "google/gemma-4-31b-it:free")
    assert "бесплатных запросов" in message and "сброс в" in message


# --- lesson transcript ------------------------------------------------------------


def _final(text: str, *, ended: float, phrase_id=None) -> Transcript:
    return Transcript(
        phrase_id=phrase_id or uuid.uuid4(),
        text_en=text,
        language="uk",
        confidence=0.9,
        stt_duration_s=0.5,
        stt_ended_at=ended,
        is_final=True,
        speech_started_at=ended - 2.0,
        speech_ended_at=ended,
    )


def test_lesson_window_keeps_last_line_after_a_pause():
    lesson = LessonTranscript(keep_s=600)
    now = 1_000.0
    lesson.add(_final("давно", ended=now - 300))
    lesson.add(_final("перше", ended=now - 100))
    lesson.add(_final("друге", ended=now - 10))
    assert [line.text for line in lesson.window(45, now=now)] == ["друге"]
    assert [line.text for line in lesson.window(45, now=now + 500)] == ["друге"]
    lesson.add(_final("пізніше", ended=now + 700))  # prunes lines older than 600 s
    assert len(lesson) == 1


# --- orchestrator in lesson mode --------------------------------------------------


@pytest.fixture
def lesson_pipeline(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "APP_MODE", "lesson")
    monkeypatch.setattr(config, "LLM_MAX_WAIT_FOR_SPEECH_END_S", 1.0)
    materials = tmp_path / "materials"
    materials.mkdir()
    (materials / "fizyka.md").write_text("# Тема 1\nЗакон Ома: I = U / R.", "utf-8")
    suggester = FakeSuggester(configured=True, answer="I = U / R\nДжерело: fizyka.md, Тема 1")
    pipeline = InterviewPipeline(
        audio=FakeAudioCapture(),
        vad=FakeVAD(),
        stt=FakeWhisperEngine(),
        translator=None,
        suggester=suggester,
        profile_mgr=FakeProfileManager(None),
        materials_library=MaterialsLibrary(materials),
    )
    pipeline._apply_materials(pipeline.materials_library.load())
    return pipeline, suggester, materials


async def _start(pipeline, **callbacks):
    out = {"cards": [], "suggestions": [], "lines": [], "statuses": []}
    pipeline.set_callbacks(
        transcript_callback=out["cards"].append,
        suggestion_callback=out["suggestions"].append,
        token_callback=lambda *_: None,
        error_callback=lambda *a, **k: None,
        audio_status_callback=lambda *a: None,
        status_callback=out["statuses"].append,
        lesson_line_callback=out["lines"].append,
        **callbacks,
    )
    pipeline._stop_event.clear()
    pipeline._loop = asyncio.get_running_loop()
    pipeline.transcript_queue = asyncio.Queue()
    task = asyncio.create_task(pipeline._async_orchestrator())
    await asyncio.sleep(0)
    return task, out


async def _stop(pipeline, task):
    pipeline._stop_event.set()
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass


async def _wait_for(predicate, attempts=100, delay=0.02):
    for _ in range(attempts):
        if predicate():
            return
        await asyncio.sleep(delay)


@pytest.mark.asyncio
async def test_finals_wait_for_the_hotkey(lesson_pipeline):
    pipeline, suggester, _ = lesson_pipeline
    task, out = await _start(pipeline)
    now = time.time()
    await pipeline.transcript_queue.put(_final("Добрий день усім.", ended=now - 120))
    await pipeline.transcript_queue.put(_final("Хто встановив закон Ома?", ended=now))
    await _wait_for(lambda: len(out["lines"]) == 2)
    await asyncio.sleep(0.1)
    assert out["cards"] == [] and suggester.calls == []

    await asyncio.to_thread(pipeline.request_answer)  # the GUI thread's hotkey
    await _wait_for(lambda: out["suggestions"])
    await _stop(pipeline, task)

    fragment, materials, previous = suggester.lesson_calls[0]
    assert fragment == "Хто встановив закон Ома?"  # the 2-minute-old line is outside 45 s
    assert "[Джерело: fizyka.md, Тема 1]" in materials
    assert previous == []
    assert out["cards"][-1].transcript == fragment
    assert out["suggestions"][-1].suggestion_status == SuggestionStatus.OK


@pytest.mark.asyncio
async def test_hotkey_waits_for_the_question_tail(lesson_pipeline):
    pipeline, suggester, _ = lesson_pipeline
    task, out = await _start(pipeline)
    await pipeline.transcript_queue.put(_final("Скажіть, будь ласка,", ended=time.time()))
    await _wait_for(lambda: out["lines"])
    tail = SpeechPhrase(
        id=uuid.uuid4(), audio_data=None, duration_s=1.0,
        captured_at=time.time() - 1, vad_end_at=time.time(),
    )
    pipeline.queues.put_final(tail)  # the end of the question is still in STT

    pipeline.request_answer()
    await asyncio.sleep(0.2)
    assert getattr(suggester, "lesson_calls", []) == []

    await pipeline.transcript_queue.put(
        _final("що таке опір?", ended=time.time(), phrase_id=tail.id)
    )
    pipeline.queues.mark_done(tail)
    await _wait_for(lambda: out["suggestions"])
    await _stop(pipeline, task)

    assert suggester.lesson_calls[0][0] == "Скажіть, будь ласка, що таке опір?"


@pytest.mark.asyncio
async def test_follow_up_gets_previous_question_and_answer(lesson_pipeline):
    pipeline, suggester, _ = lesson_pipeline
    task, out = await _start(pipeline)
    await pipeline.transcript_queue.put(_final("Що таке опір?", ended=time.time() - 50))
    await _wait_for(lambda: out["lines"])
    pipeline.request_answer()
    await _wait_for(lambda: len(out["suggestions"]) == 1)

    await pipeline.transcript_queue.put(_final("А в чому він вимірюється?", ended=time.time()))
    await _wait_for(lambda: len(out["lines"]) == 2)
    pipeline.request_answer()
    await _wait_for(lambda: len(out["suggestions"]) == 2)
    await _stop(pipeline, task)

    assert suggester.lesson_calls[1][0] == "А в чому він вимірюється?"
    assert suggester.lesson_calls[1][2] == [("Що таке опір?", suggester.answer)]


@pytest.mark.asyncio
async def test_without_materials_the_answer_is_skipped(lesson_pipeline):
    pipeline, suggester, materials = lesson_pipeline
    (materials / "fizyka.md").unlink()
    pipeline._apply_materials(pipeline.materials_library.load())
    task, out = await _start(pipeline)
    await pipeline.transcript_queue.put(_final("Що таке опір?", ended=time.time()))
    await _wait_for(lambda: out["lines"])
    pipeline.request_answer()
    await _wait_for(lambda: out["suggestions"])
    await _stop(pipeline, task)

    assert getattr(suggester, "lesson_calls", []) == []
    assert out["suggestions"][-1].suggestion_status == SuggestionStatus.SKIPPED_NO_PROFILE


@pytest.mark.asyncio
async def test_presses_without_materials_are_not_previous_questions(lesson_pipeline):
    """Pressing the hotkey before adding files must not feed empty Q&A to the model."""
    pipeline, suggester, materials = lesson_pipeline
    (materials / "fizyka.md").unlink()
    pipeline._apply_materials(pipeline.materials_library.load())
    task, out = await _start(pipeline)
    await pipeline.transcript_queue.put(_final("Що таке опір?", ended=time.time()))
    await _wait_for(lambda: out["lines"])
    for n in range(1, 4):
        pipeline.request_answer()
        await _wait_for(lambda n=n: len(out["suggestions"]) == n)

    (materials / "fizyka.md").write_text("# Тема 1\nЗакон Ома: I = U / R.", "utf-8")
    pipeline._apply_materials(pipeline.materials_library.load())
    pipeline.request_answer()
    await _wait_for(lambda: getattr(suggester, "lesson_calls", None))
    await _stop(pipeline, task)

    assert suggester.lesson_calls[0][2] == []


@pytest.mark.asyncio
async def test_clear_empties_the_lesson_transcript(lesson_pipeline):
    from interview_copilot import texts

    pipeline, suggester, _ = lesson_pipeline
    task, out = await _start(pipeline)
    await pipeline.transcript_queue.put(_final("Що таке опір?", ended=time.time()))
    await _wait_for(lambda: out["lines"])
    await asyncio.to_thread(pipeline.clear_history)
    await asyncio.sleep(0.05)
    pipeline.request_answer()
    await _wait_for(lambda: texts.NO_LESSON_SPEECH in out["statuses"])
    await _stop(pipeline, task)

    assert out["cards"] == []
    assert getattr(suggester, "lesson_calls", []) == []


@pytest.mark.asyncio
async def test_reload_materials_reports_to_the_gui(lesson_pipeline):
    pipeline, _, materials = lesson_pipeline
    loaded = []
    task, _ = await _start(pipeline, materials_callback=lambda s, c: loaded.append(c))
    (materials / "extra.txt").write_text("Потужність P = U · I", "utf-8")
    await asyncio.to_thread(pipeline.reload_materials)
    await _wait_for(lambda: loaded)
    await _stop(pipeline, task)

    assert loaded[-1].files_total == 2
    assert "[Джерело: extra.txt]" in pipeline.materials_context.text


# --- GUI ------------------------------------------------------------------------------


def test_parse_hotkey():
    from interview_copilot.gui.main_window import _MOD_ALT, _MOD_CONTROL, _MOD_SHIFT, parse_hotkey

    assert parse_hotkey("Ctrl+Shift+Q") == (_MOD_CONTROL | _MOD_SHIFT, ord("Q"))
    assert parse_hotkey("alt+F9") == (_MOD_ALT, 0x78)
    assert parse_hotkey("Ctrl+Space") == (_MOD_CONTROL, 0x20)
    assert parse_hotkey("Q") is None  # a bare key would swallow typing
    assert parse_hotkey("Ctrl+Hyper+Q") is None
    assert parse_hotkey("Ctrl+Щ") is None


def test_lesson_window_controls(tmp_path, monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from interview_copilot.gui import main_window as mw

    QApplication.instance() or QApplication([])
    monkeypatch.setattr(mw, "get_window_state_path", lambda: tmp_path / "w.json")
    window = mw.CopilotMainWindow(lesson_mode=True)
    try:
        assert not window.answer_btn.isHidden()
        assert window.profile_widget.isHidden() and not window.materials_widget.isHidden()
        requests = []
        window.on_answer_requested = lambda: requests.append(True)
        window.set_pipeline_ready(True)
        window.answer_btn.click()
        assert requests == [True]

        window.append_lesson_line("перша фраза")
        window.append_lesson_line("друга фраза")
        assert window.lesson_lbl.text() == "перша фраза друга фраза"
        window.clear_cards()
        assert window.lesson_lbl.text() == ""
    finally:
        window.close()
        window.deleteLater()


def test_settings_dialog_saves_mode_for_next_start(monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from interview_copilot.gui import settings_dialog as sd

    QApplication.instance() or QApplication([])
    for key in (
        "APP_MODE", "LESSON_OPENROUTER_MODEL", "OPENROUTER_API_KEY", "STT_BACKEND",
        "STT_DUAL_PATH_ENABLED", "AUDIO_DUAL_CHANNEL", "AUDIO_MIC_DEVICE",
        "DSP_DENOISE_ENABLED", "DEEPGRAM_API_KEY", "GROQ_API_KEY", "SONIOX_API_KEY",
        "DEEPL_API_KEY",
    ):
        monkeypatch.setattr(config, key, getattr(config, key))
    monkeypatch.setattr(config, "APP_MODE", "interview")
    saved = []
    monkeypatch.setattr(sd, "load_prefs", lambda: {"secrets": {}, "settings": {}})
    monkeypatch.setattr(sd, "save_prefs", saved.append)

    dlg = sd.SettingsDialog()
    dlg.app_mode.setCurrentIndex(dlg.app_mode.findData("lesson"))
    dlg.lesson_model.setText("nvidia/nemotron-3-ultra-550b-a55b:free")
    dlg._save()

    assert saved[0]["settings"]["APP_MODE"] == "lesson"
    assert config.APP_MODE == "interview"  # the running mode changes only after restart
    assert config.LESSON_OPENROUTER_MODEL == "nvidia/nemotron-3-ultra-550b-a55b:free"
    dlg.deleteLater()


def test_hotkey_before_start_reports_not_ready(lesson_pipeline):
    from interview_copilot import texts

    pipeline, suggester, _ = lesson_pipeline
    statuses = []
    pipeline._status_callback = statuses.append
    pipeline.request_answer()
    assert statuses == [texts.NOT_READY]
