import asyncio
import sys
import threading

from PySide6.QtWidgets import QApplication

from .. import texts
from ..audio.soundcard_wasapi import SoundCardWASAPIBackend
from ..logging_config import logger
from ..materials import MaterialsLibrary
from ..pipeline import InterviewPipeline
from ..suggestion.profile_manager import ProfileManager
from . import theme
from .main_window import CopilotMainWindow
from .signals import PipelineSignals

_SHUTDOWN_TIMEOUT_S = 8.0
_LOADING_SHUTDOWN_TIMEOUT_S = 3.0


def materials_summary(snapshot, context) -> tuple[str, str]:
    """Label and tooltip for the materials panel."""
    if snapshot is None or snapshot.is_empty:
        return "нет файлов", f"Папка: {config_materials_dir()}"
    files = context.files_total
    thousands = max(1, round(context.total_tokens / 1000))
    label = f"{files} {_plural_files(files)} · ~{thousands} тыс. токенов"
    if context.search:
        label += " · поиск по фрагментам"
    elif context.truncated:
        label += f" (в запросе {context.files_included})"
    lines = [f"Папка: {config_materials_dir()}"]
    lines += [f"{name}: {problem}" for name, problem in snapshot.problems]
    if snapshot.skipped:
        lines.append("Неподдерживаемые файлы: " + ", ".join(snapshot.skipped[:10]))
    return label, "\n".join(lines)


def _plural_files(n: int) -> str:
    if n % 10 == 1 and n % 100 != 11:
        return "файл"
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return "файла"
    return "файлов"


def config_materials_dir() -> str:
    from ..config import config

    return config.MATERIALS_DIR


def start_gui(device_id: str | None = None):
    """Entry point for the GUI app."""
    from ..config import config
    from ..settings_store import apply_prefs_to_config

    apply_prefs_to_config()
    device_id = device_id or CopilotMainWindow.load_persisted_device() or config.AUDIO_DEVICE

    app = QApplication(sys.argv)

    app.setStyleSheet(theme.app_stylesheet())

    signals = PipelineSignals()

    window = CopilotMainWindow()
    window.set_status(
        "Загрузка моделей… (первый запуск урока скачивает Whisper small — это займёт время)"
        if config.is_lesson_mode
        else "Загрузка моделей…"
    )
    window.set_pipeline_ready(False)
    window.show()
    window.install_global_hotkey()
    window.install_answer_hotkey()
    window.setup_tray()

    # Populate profile/device lists early
    profile_mgr = ProfileManager()
    profiles = profile_mgr.list_profiles()
    active = None
    try:
        snap = profile_mgr.load_active_profile()
        if snap:
            active = snap.name
    except Exception:
        pass
    window.populate_profiles(profiles, active)

    try:
        devices = SoundCardWASAPIBackend().list_devices()
        window.populate_devices(devices, device_id)
    except Exception as e:
        logger.warning(f"Could not list audio devices: {e}")
        window.populate_devices([], device_id)

    signals.transcript_ready.connect(window.upsert_transcript)
    signals.transcript_removed.connect(window.remove_transcript)
    signals.suggestion_ready.connect(window.update_suggestion)
    signals.suggestion_token.connect(window.append_token)

    def on_error_signal(msg: str, transient: bool = False, source: str | None = None):
        window.set_error(msg, transient=transient, source=source)

    signals.error_occurred.connect(on_error_signal)
    signals.status_changed.connect(window.set_status)

    def on_audio_status(is_connected: bool, msg: str):
        if is_connected:
            window.clear_persistent_error(source=texts.SRC_AUDIO)
            if not window.has_persistent_error:
                window.set_status("")
        else:
            window.set_error(msg, source=texts.SRC_AUDIO)

    signals.audio_status_changed.connect(on_audio_status)

    def on_lesson_line(line):
        window.append_lesson_line(line.text)

    def on_materials_loaded(snapshot, context):
        label, tooltip = materials_summary(snapshot, context)
        window.set_materials_summary(label, tooltip)
        if not snapshot.is_empty and not context.truncated:
            window.clear_persistent_error(source=texts.SRC_MATERIALS)

    signals.lesson_line.connect(on_lesson_line)
    signals.materials_loaded.connect(on_materials_loaded)

    pipeline_ref = []
    pipeline_ready = False
    keys_reload_pending = False

    def run_pipeline():
        try:
            pipeline = InterviewPipeline(profile_mgr=profile_mgr)
            pipeline_ref.append(pipeline)

            signals.status_changed.emit("")

            def on_transcript(result):
                signals.transcript_ready.emit(result)

            def on_transcript_remove(phrase_id):
                signals.transcript_removed.emit(phrase_id)

            def on_suggestion(result):
                signals.suggestion_ready.emit(result)

            def on_token(phrase_id, token):
                signals.suggestion_token.emit(phrase_id, token)

            def on_error(msg, transient=False, source=None):
                signals.error_occurred.emit(msg, transient, source)

            def on_audio_status(is_connected, msg):
                signals.audio_status_changed.emit(is_connected, msg)

            def on_status(msg):
                signals.status_changed.emit(msg)

            pipeline.set_callbacks(
                transcript_callback=on_transcript,
                suggestion_callback=on_suggestion,
                token_callback=on_token,
                error_callback=on_error,
                audio_status_callback=on_audio_status,
                status_callback=on_status,
                transcript_remove_callback=on_transcript_remove,
                lesson_line_callback=signals.lesson_line.emit,
                materials_callback=signals.materials_loaded.emit,
            )

            async def start_and_signal_ready():
                task = asyncio.ensure_future(pipeline.start(device_id))
                # start() clears the pause event; let it run before the GUI enables Pause.
                await asyncio.sleep(0)
                if not task.done():
                    signals.pipeline_ready.emit()
                await task

            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                loop.run_until_complete(start_and_signal_ready())
            finally:
                loop.close()
        except Exception as e:
            logger.error(f"Pipeline thread error: {e}")
            signals.status_changed.emit(f"Error: {e}")

    def reload_api_keys():
        pipeline = pipeline_ref[0]
        reload = getattr(pipeline, "reload_api_keys", None)
        if reload is None:
            window.set_error("Ключи сохранены. Перезапустите приложение.", transient=True)
            return
        try:
            reload()
        except Exception as e:
            logger.error(f"Failed to reload API keys: {e}")
            window.set_error(f"Не удалось применить ключи: {e}", transient=True)
            return
        if pipeline.suggester.is_configured:
            window.clear_persistent_error(source=texts.SRC_OPENROUTER)
        else:
            window.set_error(texts.OPENROUTER_MISSING, source=texts.SRC_OPENROUTER)
        if getattr(pipeline.translator, "is_available", False):
            window.clear_persistent_error(source=texts.SRC_DEEPL)

    def on_pipeline_ready():
        nonlocal pipeline_ready, keys_reload_pending
        pipeline_ready = True
        window.set_pipeline_ready(True)
        if keys_reload_pending:
            keys_reload_pending = False
            reload_api_keys()

    signals.pipeline_ready.connect(on_pipeline_ready)

    def on_settings_saved():
        nonlocal keys_reload_pending
        if pipeline_ready:
            reload_api_keys()
        else:
            keys_reload_pending = True

    def on_quit():
        window.save_geometry()
        window.release_global_hotkey()
        if pipeline_ref:
            # Only signal: the pipeline thread runs the full stop() as start() exits,
            # so the two threads don't tear down audio/VAD at the same time.
            pipeline_ref[0].request_stop()

    app.aboutToQuit.connect(on_quit)

    def on_profile_changed(name: str):
        if pipeline_ref:
            ok = pipeline_ref[0].set_active_profile(name)
            if not ok:
                window.set_error(f"Не удалось загрузить профиль: {name}", transient=True)
            else:
                window.clear_persistent_error(source=texts.SRC_PROFILE)
                window.set_status(f"Профиль: {name}")

    def on_device_changed(new_id):
        nonlocal device_id
        device_id = new_id
        if pipeline_ref:
            pipeline_ref[0].change_device(new_id)

    def on_pause_toggled(paused: bool):
        if not pipeline_ref:
            return
        if paused:
            pipeline_ref[0].pause_capture()
        else:
            pipeline_ref[0].resume_capture()

    def on_clear_history():
        if pipeline_ref:
            pipeline_ref[0].clear_history()

    def on_answer_requested():
        if pipeline_ref:
            pipeline_ref[0].request_answer()

    def on_add_materials(paths):
        try:
            added = MaterialsLibrary(config.MATERIALS_DIR).add_files(paths)
        except OSError as e:
            window.set_error(f"Не удалось скопировать файлы: {e}", transient=True)
            return
        if added:
            window.set_status(f"Добавлено файлов: {len(added)}. Читаю…")
            on_reload_materials()

    def on_open_materials_folder():
        try:
            os.startfile(config.MATERIALS_DIR)
        except (AttributeError, OSError) as e:
            window.set_error(f"Папка материалов: {config.MATERIALS_DIR} ({e})", transient=True)

    def on_reload_materials():
        if pipeline_ref:
            window.set_materials_summary("читаю…")
            pipeline_ref[0].reload_materials()

    window.on_answer_requested = on_answer_requested
    window.on_add_materials = on_add_materials
    window.on_open_materials_folder = on_open_materials_folder
    window.on_reload_materials = on_reload_materials
    window.on_profile_changed = on_profile_changed
    window.on_device_changed = on_device_changed
    window.on_pause_toggled = on_pause_toggled
    window.on_clear_history = on_clear_history
    window.on_settings_saved = on_settings_saved

    pipeline_thread = threading.Thread(target=run_pipeline, daemon=True)
    pipeline_thread.start()

    exit_code = app.exec()

    # A running pipeline needs time to notice the stop (≤1 s) and join its workers
    # (≤3 s each); while models are still loading there is nothing to wait for.
    pipeline_thread.join(
        timeout=_SHUTDOWN_TIMEOUT_S if pipeline_ref else _LOADING_SHUTDOWN_TIMEOUT_S
    )

    if pipeline_thread.is_alive():
        import os
        logger.warning("Pipeline thread did not terminate in time. Forcing exit.")
        os._exit(exit_code)

    sys.exit(exit_code)


if __name__ == "__main__":
    start_gui()
