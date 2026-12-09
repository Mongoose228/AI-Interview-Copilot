"""Compare free OpenRouter models on Ukrainian lesson questions (lesson-mode prompts).

Each model answers the same questions about the same materials: some answerable,
some not in the materials (the model must say «У матеріалах цього немає»). The
report records the answers, time to first token and total time; read the answers
yourself to judge correctness.

Free models are limited to 20 requests/min and 50/day (fewer than 10 credits
bought), so the defaults stay at ~30 requests with a pause between them.

    python scripts/compare_free_models.py --dry-run
    python scripts/compare_free_models.py --out compare_free_models.json
    python scripts/compare_free_models.py --materials path/to/folder --questions q.json

``--questions`` is a JSON list of {"fragment": "...", "answerable": true/false}.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

from openai import AsyncOpenAI

from interview_copilot.config import config
from interview_copilot.materials import MaterialsLibrary, render_materials
from interview_copilot.materials.loader import MaterialFile, MaterialSection
from interview_copilot.settings_store import apply_prefs_to_config
from interview_copilot.suggestion.lesson_prompt import (
    NOT_IN_MATERIALS,
    build_lesson_system_prompt,
    build_lesson_user_prompt,
)

DEFAULT_MODELS = [
    "nvidia/nemotron-3.5-super-vl:free",
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "google/gemma-4-31b-it:free",
    "nvidia/nemotron-3.5-lightning:free",
]

SAMPLE_MATERIALS = (
    MaterialFile(
        "fizyka_konspekt.md",
        (
            MaterialSection(
                "fizyka_konspekt.md",
                "Тема 1. Закон Ома",
                "Закон Ома для ділянки кола: сила струму прямо пропорційна напрузі і "
                "обернено пропорційна опору, I = U / R. Закон встановив німецький фізик "
                "Георг Ом у 1826 році. Одиниця опору — ом (Ом).",
            ),
            MaterialSection(
                "fizyka_konspekt.md",
                "Тема 2. З'єднання провідників",
                "При послідовному з'єднанні загальний опір дорівнює сумі опорів: "
                "R = R1 + R2. Сила струму в усіх провідниках однакова. При паралельному "
                "з'єднанні однакова напруга, а 1/R = 1/R1 + 1/R2.",
            ),
            MaterialSection(
                "fizyka_konspekt.md",
                "Тема 3. Робота і потужність струму",
                "Потужність струму P = U · I, вимірюється у ватах (Вт). Робота струму "
                "A = U · I · t. Закон Джоуля — Ленца: кількість теплоти Q = I² · R · t.",
            ),
        ),
    ),
)

SAMPLE_QUESTIONS = [
    {
        "fragment": "так, добре, переходимо далі. Отже скажіть мені будь ласка хто і коли "
        "встановив закон ома",
        "answerable": True,
    },
    {
        "fragment": "ми розглянули послідовне з'єднання. а от який буде загальний опір якщо "
        "провідники з'єднані паралельно",
        "answerable": True,
    },
    {
        "fragment": "запишіть формулу. як обчислити потужність струму і в чому вона "
        "вимірюється",
        "answerable": True,
    },
    {
        "fragment": "хто пам'ятає закон джоуля ленца що він визначає",
        "answerable": True,
    },
    {
        "fragment": "при послідовному зʼєднанні що можна сказати про силу струму в "
        "провідниках",
        "answerable": True,
    },
    {
        "fragment": "а тепер питання на кмітливість. що таке надпровідність і за якої "
        "температури вона виникає",
        "answerable": False,
    },
    {
        "fragment": "хто відкрив електрон в якому році",
        "answerable": False,
    },
    {
        "fragment": "поясніть будь ласка принцип роботи трансформатора",
        "answerable": False,
    },
]


def _says_not_in_materials(answer: str) -> bool:
    return NOT_IN_MATERIALS.rstrip(".").lower() in answer.lower()


async def _ask(
    client: AsyncOpenAI, model: str, system: str, user: str, effort: str = "none"
) -> dict:
    started = time.monotonic()
    first_token = None
    text = ""
    reasoning_chars = 0
    finish_reason = None
    try:
        stream = await client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.2,
            max_tokens=config.LESSON_MAX_LLM_TOKENS,
            stream=True,
            # Same as the app: thinking eats the token budget and delays the answer.
            extra_body={} if effort == "default" else {"reasoning": {"effort": effort}},
        )
        async for chunk in stream:
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            finish_reason = choice.finish_reason or finish_reason
            # Reasoning models stream their thinking separately (OpenRouter extension).
            reasoning = (choice.delta.model_extra or {}).get("reasoning")
            if reasoning:
                reasoning_chars += len(reasoning)
            if choice.delta.content:
                if first_token is None:
                    first_token = time.monotonic() - started
                text += choice.delta.content
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}", "total_s": time.monotonic() - started}
    return {
        "answer": text.strip(),
        "first_token_s": first_token,
        "total_s": time.monotonic() - started,
        "finish_reason": finish_reason,
        "reasoning_chars": reasoning_chars,
    }


def _summary(rows: list[dict]) -> dict:
    ok = [r for r in rows if r.get("answer")]  # errors and empty answers fail
    answerable = [r for r in ok if r["answerable"]]
    unanswerable = [r for r in ok if not r["answerable"]]
    firsts = [r["first_token_s"] for r in ok if r.get("first_token_s") is not None]
    return {
        "requests": len(rows),
        "errors_or_empty": len(rows) - len(ok),
        "answered_when_answerable": sum(
            not _says_not_in_materials(r["answer"]) for r in answerable
        ),
        "answerable": len(answerable),
        "refused_when_not_in_materials": sum(
            _says_not_in_materials(r["answer"]) for r in unanswerable
        ),
        "not_in_materials": len(unanswerable),
        "cited_source": sum("джерело" in r["answer"].lower() for r in answerable),
        "mean_first_token_s": round(sum(firsts) / len(firsts), 2) if firsts else None,
    }


async def main_async(args) -> int:
    apply_prefs_to_config()
    if not config.OPENROUTER_API_KEY:
        print("OPENROUTER_API_KEY не задан (.env или настройки приложения).", file=sys.stderr)
        return 2

    if args.materials:
        files = MaterialsLibrary(args.materials).load().files
    else:
        files = SAMPLE_MATERIALS
    context = render_materials(files, config.LESSON_CONTEXT_TOKEN_BUDGET)
    questions = (
        json.loads(Path(args.questions).read_text(encoding="utf-8"))
        if args.questions
        else SAMPLE_QUESTIONS
    )[: args.limit or None]
    models = args.models or DEFAULT_MODELS
    total = len(models) * len(questions)
    print(
        f"{len(models)} моделей × {len(questions)} вопросов = {total} запросов; "
        f"материалы ~{context.tokens} токенов"
    )
    if args.dry_run:
        return 0

    client = AsyncOpenAI(api_key=config.OPENROUTER_API_KEY, base_url=config.OPENROUTER_BASE_URL)
    system = build_lesson_system_prompt(context.text)
    report = {"materials_tokens": context.tokens, "models": {}}
    try:
        for model in models:
            rows = []
            for i, q in enumerate(questions, 1):
                user = build_lesson_user_prompt(
                    q["fragment"], window_s=config.LESSON_QUESTION_WINDOW_S
                )
                result = await _ask(client, model, system, user, args.reasoning)
                rows.append({"fragment": q["fragment"], "answerable": q["answerable"], **result})
                shown = (
                    result.get("answer")
                    or result.get("error")
                    or f"(пустой ответ, finish_reason={result.get('finish_reason')})"
                )
                print(f"[{model}] {i}/{len(questions)}: {shown[:120]!r}")
                await asyncio.sleep(args.delay)
            report["models"][model] = {"summary": _summary(rows), "rows": rows}
            print(json.dumps({model: report["models"][model]["summary"]}, ensure_ascii=False))
    finally:
        await client.close()
        Path(args.out).write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"Отчёт: {args.out}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="*", help="OpenRouter model ids")
    parser.add_argument("--materials", help="materials folder (default: built-in sample)")
    parser.add_argument("--questions", help="JSON list of {fragment, answerable}")
    parser.add_argument("--out", default="compare_free_models.json")
    parser.add_argument(
        "--delay", type=float, default=3.5, help="seconds between requests (20/min limit)"
    )
    parser.add_argument("--dry-run", action="store_true", help="only count the requests")
    parser.add_argument("--limit", type=int, default=0, help="ask only the first N questions")
    parser.add_argument(
        "--reasoning",
        default=config.LESSON_REASONING_EFFORT,
        help="reasoning effort: none|minimal|low|medium|high|default",
    )
    return asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
