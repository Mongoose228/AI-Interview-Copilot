"""User-facing texts (Russian) shared by the pipeline and the GUI."""

# Status line.
LISTENING = "Слушаю…"
PAUSED = "Пауза"
TRANSCRIBING = "Распознаю…"
THINKING = "Думаю…"
WAITING_FOR_QUESTION_END = "Жду конец фразы…"
NOT_READY = "Ещё загружаюсь — нажмите чуть позже."
NO_LESSON_SPEECH = "Пока нечего отправлять: за последние секунды речь не распознана."

# Sent to the LLM instead of materials when the search finds no matching chunk.
NOTHING_FOUND_IN_MATERIALS = "(Пошук у матеріалах не знайшов фрагментів на цю тему.)"

# Errors (``source`` tags let one subsystem clear its error without hiding another's).
SRC_AUDIO = "audio"
SRC_OPENROUTER = "openrouter"
SRC_PROFILE = "profile"
SRC_DEEPL = "deepl"
SRC_MATERIALS = "materials"
SRC_VAD = "vad"

OPENROUTER_MISSING = "Не задан API-ключ OpenRouter. Укажите его в настройках или .env."
NO_PROFILE = "Нет профиля кандидата. Создайте .md-файл в папке профилей."
NO_MATERIALS = "Нет материалов. Добавьте файлы (.pdf, .docx, .md, .txt) кнопкой «Файлы»."
DEEPL_UNAVAILABLE = (
    "Перевод DeepL недоступен. Укажите DEEPL_API_KEY или TRANSLATION_BACKEND=none."
)
NLLB_UNAVAILABLE = "Перевод NLLB недоступен. Установите: pip install -e '.[nllb]'"
VAD_FAILED = "Не загрузилась модель VAD: распознавание речи отключено. Подробности в логе."
AUDIO_ACTIVE = "Захват звука активен"
AUDIO_LOST = "Аудиоустройство потеряно: {error}"
AUDIO_RECONNECTING = "Переподключение… ({attempt}/{total})"
STREAM_FALLBACK = (
    "Потоковое распознавание недоступно ({reason}). Перешёл на распознавание по фразам."
)
PROCESSING_ERROR = "Ошибка обработки: {error}"
TASK_ERROR = "Ошибка задачи: {error}"
SUGGESTION_FAILED = "Не удалось получить ответ ИИ: {error}"
TRANSCRIPTION_ERROR = "Ошибка распознавания: {error}"


def materials_truncated(included: int, total: int) -> str:
    return (
        f"Материалы не помещаются в контекст модели: в запрос попадает {included} из "
        f"{total} файлов. Уберите лишнее или уменьшите файлы."
    )
