"""Minimal in-app settings: mode, API keys, STT and capture options."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QVBoxLayout,
)

from ..config import config
from ..settings_store import load_prefs, save_prefs
from . import theme


class SettingsDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Настройки — AI Interview Copilot")
        self.setMinimumWidth(460)
        self.setStyleSheet(theme.settings_dialog_style())

        prefs = load_prefs()
        secrets = prefs.get("secrets") or {}
        settings = prefs.get("settings") or {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 16)
        layout.setSpacing(10)

        brand = QLabel("AI Interview Copilot")
        brand.setStyleSheet(
            f"color: {theme.TEXT_PRIMARY}; font-size: 16px; font-weight: 600;"
        )
        layout.addWidget(brand)
        subtitle = QLabel("Режим, ключи, распознавание речи и захват звука")
        subtitle.setStyleSheet(theme.caption_style())
        layout.addWidget(subtitle)

        # One form so the label column lines up across sections.
        form = QFormLayout()
        form.setHorizontalSpacing(14)
        form.setVerticalSpacing(8)
        form.setContentsMargins(0, 4, 0, 0)
        form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)

        def section(title: str) -> None:
            hdr = QLabel(title)
            hdr.setObjectName("SectionHeader")
            form.addRow(hdr)

        section("РЕЖИМ")

        self.app_mode = QComboBox()
        self.app_mode.addItem("Собеседование (английский, ответ на каждый вопрос)", "interview")
        self.app_mode.addItem("Урок (украинский, ответ по материалам по клавише)", "lesson")
        current_mode = settings.get("APP_MODE") or config.APP_MODE
        self.app_mode.setCurrentIndex(max(0, self.app_mode.findData(current_mode)))
        form.addRow("Режим", self.app_mode)

        self.lesson_model = QLineEdit(
            settings.get("LESSON_OPENROUTER_MODEL") or config.LESSON_OPENROUTER_MODEL
        )
        self.lesson_model.setPlaceholderText("например, nvidia/nemotron-3.5-super-vl:free")
        self.lesson_model.setToolTip(
            "Модель OpenRouter для режима урока. Бесплатные модели оканчиваются на :free"
        )
        form.addRow("Модель урока", self.lesson_model)

        section("API-КЛЮЧИ")

        self.openrouter = QLineEdit(
            secrets.get("OPENROUTER_API_KEY") or config.OPENROUTER_API_KEY or ""
        )
        self.openrouter.setEchoMode(QLineEdit.Password)
        self.openrouter.setPlaceholderText("Нужен для ответов ИИ")
        self.deepgram = QLineEdit(
            secrets.get("DEEPGRAM_API_KEY") or config.DEEPGRAM_API_KEY or ""
        )
        self.deepgram.setEchoMode(QLineEdit.Password)
        self.groq = QLineEdit(secrets.get("GROQ_API_KEY") or config.GROQ_API_KEY or "")
        self.groq.setEchoMode(QLineEdit.Password)
        self.soniox = QLineEdit(
            secrets.get("SONIOX_API_KEY") or config.SONIOX_API_KEY or ""
        )
        self.soniox.setEchoMode(QLineEdit.Password)
        self.deepl = QLineEdit(secrets.get("DEEPL_API_KEY") or config.DEEPL_API_KEY or "")
        self.deepl.setEchoMode(QLineEdit.Password)

        form.addRow("OpenRouter", self.openrouter)
        form.addRow("Deepgram (необяз.)", self.deepgram)
        form.addRow("Groq (необяз.)", self.groq)
        form.addRow("Soniox (необяз.)", self.soniox)
        form.addRow("DeepL", self.deepl)

        section("РАСПОЗНАВАНИЕ РЕЧИ")

        self.stt_backend = QComboBox()
        # Local first; cloud backends optional / paid — not recommended by default.
        self.stt_backend.addItems(["whisper", "deepgram", "groq", "soniox"])
        current = settings.get("STT_BACKEND") or config.STT_BACKEND or "whisper"
        idx = self.stt_backend.findText(current)
        if idx >= 0:
            self.stt_backend.setCurrentIndex(idx)

        self.mic_device = QLineEdit(
            settings.get("AUDIO_MIC_DEVICE") or config.AUDIO_MIC_DEVICE or ""
        )
        self.mic_device.setPlaceholderText("id микрофона (необяз., двухканальный режим)")

        form.addRow("Движок STT", self.stt_backend)
        form.addRow("Микрофон (id)", self.mic_device)
        layout.addLayout(form)

        opts_hdr = QLabel("ПАРАМЕТРЫ")
        opts_hdr.setObjectName("SectionHeader")
        layout.addWidget(opts_hdr)

        self.dual_path = QCheckBox(
            "Быстрый предварительный текст (tiny.en) + точный финальный (собеседование)"
        )
        self.dual_path.setChecked(
            bool(settings.get("STT_DUAL_PATH_ENABLED", config.STT_DUAL_PATH_ENABLED))
        )
        self.dual_channel = QCheckBox(
            "Слушать и микрофон — чтобы ваш голос не принимался за вопрос"
        )
        self.dual_channel.setChecked(
            bool(settings.get("AUDIO_DUAL_CHANNEL", config.AUDIO_DUAL_CHANNEL))
        )
        self.denoise = QCheckBox("Лёгкое шумоподавление")
        self.denoise.setChecked(
            bool(settings.get("DSP_DENOISE_ENABLED", config.DSP_DENOISE_ENABLED))
        )
        layout.addWidget(self.dual_path)
        layout.addWidget(self.dual_channel)
        layout.addWidget(self.denoise)

        hint = QLabel(
            "Рекомендуется STT = whisper (локально, бесплатно). Deepgram/Groq/Soniox — "
            "необязательные платные облачные сервисы. Ключи и модель урока применяются "
            "сразу; режим, движок STT, предварительный текст и микрофон — после перезапуска."
        )
        hint.setObjectName("HintLabel")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Save).setDefault(True)
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        row = QHBoxLayout()
        row.addStretch()
        row.addWidget(buttons)
        layout.addLayout(row)

    def _save(self) -> None:
        prefs = load_prefs()
        prefs["secrets"] = {
            "OPENROUTER_API_KEY": self.openrouter.text().strip(),
            "DEEPGRAM_API_KEY": self.deepgram.text().strip(),
            "GROQ_API_KEY": self.groq.text().strip(),
            "SONIOX_API_KEY": self.soniox.text().strip(),
            "DEEPL_API_KEY": self.deepl.text().strip(),
        }
        lesson_model = self.lesson_model.text().strip() or config.LESSON_OPENROUTER_MODEL
        prefs["settings"] = {
            **(prefs.get("settings") or {}),
            # APP_MODE is only read at startup: the live config keeps the running mode.
            "APP_MODE": self.app_mode.currentData(),
            "LESSON_OPENROUTER_MODEL": lesson_model,
            "STT_BACKEND": self.stt_backend.currentText(),
            "STT_DUAL_PATH_ENABLED": self.dual_path.isChecked(),
            "AUDIO_DUAL_CHANNEL": self.dual_channel.isChecked(),
            "AUDIO_MIC_DEVICE": self.mic_device.text().strip() or None,
            "DSP_DENOISE_ENABLED": self.denoise.isChecked(),
        }
        save_prefs(prefs)
        # Running engines only see new keys after InterviewPipeline.reload_api_keys().
        for key, value in prefs["secrets"].items():
            object.__setattr__(config, key, value or None)
        object.__setattr__(config, "LESSON_OPENROUTER_MODEL", lesson_model)
        object.__setattr__(config, "STT_BACKEND", prefs["settings"]["STT_BACKEND"])
        object.__setattr__(
            config, "STT_DUAL_PATH_ENABLED", prefs["settings"]["STT_DUAL_PATH_ENABLED"]
        )
        object.__setattr__(
            config, "AUDIO_DUAL_CHANNEL", prefs["settings"]["AUDIO_DUAL_CHANNEL"]
        )
        object.__setattr__(
            config, "AUDIO_MIC_DEVICE", prefs["settings"]["AUDIO_MIC_DEVICE"]
        )
        object.__setattr__(
            config, "DSP_DENOISE_ENABLED", prefs["settings"]["DSP_DENOISE_ENABLED"]
        )
        self.accept()
