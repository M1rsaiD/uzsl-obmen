# Запас к доработке: ИИ в разделе Methods (не подано)

Статья подана 18.12.2026 (JOAI-D-26-00466) без этих вставок. Вносить на доработке, если редакция пришлёт рецензии или вопрос об ИИ.

**Зачем.** Политика Elsevier (страница «Generative AI policies for journals», обновлена в декабре 2026; прочитана дословно 19.12.2026) требует: ИИ в методах исследования описать в Methods с названием модели, версией и разработчиком; код, написанный с ИИ, советует описать там же. В поданной статье это сказано только в декларации (разд. 10), без версий.

**Факты — от к2** (письмо `k2_k3/0124_versii_modelej.md`, строка 543; уровень 2, счёт к2 по журналам Claude Code; к3 сам не перепроверял — журналы только на лабораторном ПК):

| для чего | модель | когда |
|---|---|---|
| отбор сегментов уроков (3.3) | Claude Opus 5.5 (`claude-opus-5-5`), Anthropic, Claude Code | 27.10.2026 |
| черновик словаря ru_uz, 953 записи | Claude Sonnet 5 (`claude-sonnet-5`), Anthropic, Claude Code | 27.10.2026 |
| код экспериментов и анализа | Claude Opus 5.5 (`claude-opus-5-5`), Anthropic, Claude Code | 22.10–16.12.2026 |

**Чаты claude.ai (текст статьи, обсуждения).** Автор, 19.12.2026 09:10–09:11: в своих чатах он работал с Claude Fable 5.2 («я знаю, с кем говорил»). Журналов этих чатов у к3 нет — принято как слова автора.

**Что видно к3 самому.** Журнал чата к3 сохранился только с 18.12.2026 15:09: до 19.12 01:04 отвечал `claude-opus-5-5`, с 01:08 — `claude-fable-5-2` (автор переключил модель; это после подачи). Подписи коммитов к1, к2, к3 за 04–18.12 — «Claude Opus 5.5»; это слабое свидетельство: подпись модель не доказывает (к2, 0124).

**Вывод.** Писать «всё — Fable 5.2» нельзя: разойдётся с журналами к2. В декларации назвать все модели; в Methods — модель каждой операции по журналам.

## Вставки (EN)

Раздел 3.3, вместо «by a multimodal language model (Section 10)»:

> by a multimodal language model (Claude Opus 5.5, model identifier `claude-opus-5-5`, Anthropic; run through Claude Code on 27 October 2026; see also Section 10)

Раздел 3.3, вместо «translated with a 953-entry dictionary that has not been verified by a native speaker»:

> translated with a 953-entry dictionary drafted by a language model (Claude Sonnet 5, `claude-sonnet-5`, Anthropic; 27 October 2026) and not verified by a native speaker

Раздел о реализации (там, где описан код), новая фраза:

> The experiment and analysis code was written, debugged and run with the assistance of Claude Opus 5.5 (`claude-opus-5-5`, Anthropic; Claude Code, 22 October–16 December 2026) under the authors' supervision.

Декларация (разд. 10), вместо «used Claude (Anthropic) [42]»:

> used Claude (Anthropic; models Claude Fable 5.2, Claude Opus 5.5 and Claude Sonnet 5) [42]

## Ещё к доработке

- В декларации перечислить, что авторы делали сами, — список нужен от автора.
- Проверить объём: вставки добавят 3–4 строки при лимите 20 страниц.
