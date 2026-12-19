# Запас к доработке: ИИ в разделе Methods (не подано)

Статья подана 18.12.2026 (JOAI-D-26-00466) без этих вставок. Вносить на доработке, если редакция пришлёт рецензии или вопрос об ИИ.

**Зачем.** Политика Elsevier (страница «Generative AI policies for journals», обновлена в декабре 2026; прочитана дословно 19.12.2026) требует: ИИ в методах исследования описать в Methods с названием модели, версией и разработчиком; код, написанный с ИИ, советует описать там же. В поданной статье это сказано только в декларации (разд. 10), без версий.

**Факты — от к2** (письмо `k2_k3/0124_versii_modelej.md`, строка 543; уровень 2, счёт к2 по журналам Claude Code; к3 сам не перепроверял — журналы только на лабораторном ПК):

| для чего | модель | когда |
|---|---|---|
| отбор сегментов уроков (3.3) | Claude Opus 5.5 (`claude-opus-5-5`), Anthropic, Claude Code | 27.10.2026 |
| черновик словаря ru_uz, 953 записи | Claude Sonnet 5 (`claude-sonnet-5`), Anthropic, Claude Code | 27.10.2026 |
| код экспериментов и анализа | Claude Opus 5.5 (`claude-opus-5-5`), Anthropic, Claude Code | 22.10–16.12.2026 |

Не установлено: версии моделей, которыми писался и правился текст статьи (сессии claude.ai). Трейлеры коммитов модель не доказывают (к2, 0124).

## Вставки (EN)

Раздел 3.3, вместо «by a multimodal language model (Section 10)»:

> by a multimodal language model (Claude Opus 5.5, model identifier `claude-opus-5-5`, Anthropic; run through Claude Code on 27 October 2026; see also Section 10)

Раздел 3.3, вместо «translated with a 953-entry dictionary that has not been verified by a native speaker»:

> translated with a 953-entry dictionary drafted by a language model (Claude Sonnet 5, `claude-sonnet-5`, Anthropic; 27 October 2026) and not verified by a native speaker

Раздел о реализации (там, где описан код), новая фраза:

> The experiment and analysis code was written, debugged and run with the assistance of Claude Opus 5.5 (`claude-opus-5-5`, Anthropic; Claude Code, 22 October–16 December 2026) under the authors' supervision.

## Ещё к доработке

- В декларации перечислить, что авторы делали сами, — список нужен от автора.
- Проверить объём: вставки добавят 3–4 строки при лимите 20 страниц.
