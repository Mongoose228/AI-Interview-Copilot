from PySide6.QtCore import QObject, Signal


class PipelineSignals(QObject):
    transcript_ready = Signal(object)
    transcript_removed = Signal(object)
    suggestion_ready = Signal(object)
    suggestion_token = Signal(object, str)
    # msg, transient, source (None or a texts.SRC_* tag)
    error_occurred = Signal(str, bool, object)
    status_changed = Signal(str)
    audio_status_changed = Signal(bool, str)
    pipeline_ready = Signal()
    # Lesson mode
    lesson_line = Signal(object)  # LessonLine
    materials_loaded = Signal(object, object)  # MaterialsSnapshot, MaterialsContext
