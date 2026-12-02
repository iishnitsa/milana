# One-shot Agentic Execution Architecture для Milana: исследовательский отчёт

**Статус:** исследовательский документ (без изменений кода/кэша/промптов/зависимостей).  
**Дата анализа:** 2026-11-23.  
**Рабочая ветка/состояние:** `autumn_experiments`, рабочее дерево dirty/uncommitted; существующие изменения не относятся к этому отчёту.  
**Основание:** статический анализ репозитория Milana и артефактов чата `data/chats/7ru2g3w0z6v7/`. Эксперименты, меняющие состояние проекта, не запускались.

## Легенда маркировки

- **Факт** — подтверждено кодом/файлом/логом в репозитории; по возможности указаны пути и строки.
- **Предложение** — рекомендуемый дизайн для целевой архитектуры; не реализовано.
- **Гипотеза** — правдоподобное следствие фактов, требующее проверки.
- **Открытый вопрос** — решение нельзя принять без дополнительного анализа, эксперимента или продуктового выбора.

---

## 1. Executive summary

**Факт.** Milana сейчас — локально ориентированная агентная система с двумя ролями (оператор Milana, исполнитель Ivan), иерархической делегацией, текстовым протоколом команд `!!!command!!!args`, tool dispatch через `tools_selector`, историей в SQLite/Chroma, последовательным replay-кэшем `cache.db`, планированием GIGO, critic-проверкой и провайдерами LLM (Ollama/OpenAI/llama.cpp и др.). Архитектура описана в `README.md` и реализована в основном в `cross_gpt.py`, `chat_manager.py`, `rag_constructor.py`, `system_tools/*`, `model_providers/*`.

**Факт.** Текущий цикл не является “one-shot”: `worker()` чередует ходы `agent_func(...,0/1)` в `while`, `agent_func()` сам содержит `while not global_state.stop_agent`, после tool execution результат записывается в историю и подаётся следующему шагу модели в том же цикле (`cross_gpt.py:4337-4422,4491-4548`).

**Предложение.** Целевая “One-shot Agentic Execution Architecture” должна сохранить агентность (оценка, размышление, решение, инструмент, повторная оценка), но перенести ответственность за продолжение цикла во внешний детерминированный оркестратор. Каждый вызов модели — отдельная ограниченная операция с явным входным состоянием и явным структурированным выходом. Модель принимает решения; код выполняет инструменты, валидирует протокол/схему, хранит состояние, выбирает следующий допустимый шаг.

**Ключевой вывод.** Для малых локальных моделей через Ollama главный выигрыш даёт не “ещё один умный промпт”, а **жёсткое сужение контракта**: маленький вход, один шаг, явный state, машинно-проверяемый output, ограниченный набор допустимых действий, детерминированная обработка ошибок и replay/trace. Текущий `cache.db` полезен как replay-механизм, но **не подходит** как модель task-state для one-shot оркестрации без изменения семантики.

---

## 2. Текущее состояние Milana

### 2.1 Карта ключевых компонентов

| Область | Файлы/символы | Роль | Статус |
|---|---|---|---|
| Agent loop / orchestration | `cross_gpt.py`: `worker`, `agent_func`, `GlobalState`, `tools_selector`, `ask_model/_ask_model_impl`, `analyze_protocol`, `find_and_match_command`, `remove_commands_roles`, `save_emb_dialog`, `gigo/gigo_adv`, `critic` | Центральный runtime: состояние, вызов модели, парсинг команд, выполнение инструментов, иерархия, критик, память | **Факт** |
| Chat/history | `chat_manager.py`: `create_chat`, `get_chat_context`, `update_history`, `delete_chat`, `vectorize_dropped_messages`; `rag_constructor.py`: `get_history`, `prompt_assembler`, `rag_constructor` | Системные промпты, история сообщений, RAG-сборка контекста, ленивая векторизация при overflow | **Факт** |
| Tool loading/registry | `cross_gpt.py`: `mod_loader`, `system_tools_loader`, `initialize_work`, `set/push/pop/ensure_active_agent_tools`, `GlobalState.tools_commands_dict` | Загрузка system/default/custom/MCP tools, привязка toolset к agent/session | **Факт** |
| Tool protocol | `cross_gpt.py`: `_find_command_markers`, `find_and_match_command`, `analyze_protocol`, `tools_selector`, `_format_tools_for_api` | Текстовые `!!!...!!!` команды, валидация, fuzzy-подсказки, native tool calls → текстовый marker | **Факт** |
| System tools / flow control | `system_tools/ivan/start_dialog.py`, `system_tools/milana/create_executor.py`, `system_tools/milana/end_dialog.py`, `system_tools/skip.py`, `system_tools/librarian.py` | Делегация, создание/пересоздание исполнителя, завершение диалога, skip, внутренний поиск | **Факт** |
| Providers | `model_providers/ollama_provider.py`, `openai_provider.py`, `llama_cpp_provider.py`, etc. | Единый connect/ask/chat/embeddings контракт на уровне модулей, разные transport/capabilities | **Факт** |
| Cache/replay | `cross_gpt.py`: `@cacher`, `@no_cache`, `read_cache`, `write_cache`, `cache.db` | Последовательный replay/slot cache для возобновления/детерминированных replay-путей | **Факт** |
| Memory/RAG/embeddings | `cross_gpt.py`: `init_chromadb`, `coll_exec`, `get_embs`, `save_emb_dialog`; `chat_manager.py`; `rag_constructor.py` | Chroma коллекции, embeddings, RAG retrieval, сохранение диалогов/результатов | **Факт** |
| Filesystem | `filesystem/api.py`, `cross_gpt.py` imports/pipeline wiring | File tools через отдельный FS API/session abstraction | **Факт** (интеграция есть; детальный FS контракт не раскрыт полностью в этом отчёте) |
| UI/settings | `ui.py`, `chatsettings.db`, `data/settings.db` | Настройки чата/глобальные, запуск, отображение логов | **Факт** |

### 2.2 Текущий агентный цикл

```mermaid
flowchart TD
    U[User task] --> W[worker]
    W --> SD[start_dialog: GIGO + Milana chat + toolset]
    SD -->|dialog_state false| FB[critic/user feedback]
    FB --> W
    SD --> L{dialog_state?}
    L -->|yes| IE[agent_func Ivan, sid=conversations-0]
    IE --> IM[agent_func Milana, sid=conversations-1]
    IM --> L
    IE --> TD{task_delegated?}
    TD -->|yes| L
    IM --> DS{dialog_state?}
    DS -->|no, critic retry| SD
    DS -->|no, result ready| W
    DS -->|yes| L
```

**Факт.** `worker()` (`cross_gpt.py:4491-4548`) сбрасывает состояние диалога, вызывает `start_dialog`, затем чередует `agent_func(talk_prompt,0)` и `agent_func(talk_prompt,1)`. При `task_delegated` делает `continue`; при завершении диалога использует `dialog_result`/critic feedback/повторный `start_dialog`.

**Факт.** `agent_func()` (`cross_gpt.py:4337-4422`) — цикл по `stop_agent`, с лимитом `max_messages_before_answer`, опциональной обработкой client interrupt, сборкой контекста через `get_chat_context`, вызовом `ask_model(..., purpose='agent', situational=situational_assessment)`, очисткой `remove_commands_roles`, dispatch через `tools_selector`. Результат инструмента пишется в историю как `func_role_text` и становится `talk_prompt` следующего шага. Обычный текст без команды завершает текущий ход агента и возвращает текст наверх.

### 2.3 Как вызывается модель

**Факт.** `ask_model()` (`cross_gpt.py:2046-2070`) — обёртка выбора model tier (`use_small`, `purpose`, small-until-protocol escalation) и вызова `_ask_model_impl()`, с восстановлением предыдущего tier.

**Факт.** `_ask_model_impl()` (`cross_gpt.py:2071-2296`) поддерживает 3 режима:
1. **Completions/string**: `not do_chat_construct`.
2. **Chat без native function calling**: `do_chat_construct and not native_func_call`.
3. **Chat с native function calling**: `do_chat_construct and native_func_call`, инструменты форматируются `_format_tools_for_api`, ответные `tool_calls` преобразуются обратно в текстовые маркеры `\n!!!name!!!arguments`.

**Факт.** Есть situational assessment: инструкции инжектируются в system; после ответа полный оригинал логируется, затем `_apply_final_trim` отрезает подготовительную часть по `--FINAL--`/`--ИТОГ--` (и legacy/fallback словам, см. `cross_gpt.py:1990-2043,2082-2097,2153-2273`).

**Факт.** Контекстная защита: при оценке `est > token_limit - 1000` выбрасывается `RuntimeError("ContextOverflowError")`; многие вызывающие ловят и ретраят с `text_cutter` (`cross_gpt.py:2106-2109`).

### 2.4 Интерфейс инструментов/команд

**Факт.** Текстовый протокол: маркеры команд ищутся regex `[!¡]{1,3}\s*([\w\s]+?)\s*[!¡]{1,3}`; `find_and_match_command` сопоставляет известной команде; `analyze_protocol` проверяет множественность, позицию, markdown/json/inline-конфликты, unknown command + fuzzy suggestion через `difflib.SequenceMatcher` (ratio>=0.8, length delta<=2). `tools_selector` исполняет одну команду, skip-команды проверяются до обычного protocol path; multi-marker отклоняется (`cross_gpt.py:3917-4335`).

**Факт.** Результат инструмента — строка. Non-system tool exception преобразуется в `"__TOOL_ERROR__:..."`; системные инструменты при ошибке/не-str результате считаются фатальными (`sys.exit(1)`). `agent_func` пишет результат инструмента в историю как функцию и продолжает цикл, если `stop_agent` не установлен.

**Факт.** Native function calling не заменяет протокол: tool_calls конвертируются в `!!!function!!!arguments`, затем обычный text-command pipeline может обработать их (`cross_gpt.py:2275-2296`).

### 2.5 История, промежуточные результаты, память

| Механизм | Реализация | Назначение | Ограничение/риск |
|---|---|---|---|
| Chat history | `system_prompts`, `rag_messages` в `chatsettings.db`/memory SQL; `chat_manager.update_history/get_chat_context` | Основной контекст диалога | Рост контекста; role/marker parsing чувствителен к формату |
| RAG prompt assembly | `rag_constructor.py` | Сборка system+summary+RAG+recent | При overflow полагается на summary/RAG; качество зависит от embeddings/summaries |
| Lazy vectorization | `chat_manager.vectorize_dropped_messages`, `update_history(force_vectorize=False)` | Не писать embeddings сразу, векторизовать dropped/overflow | Сложная семантика shared/internal сообщений; ошибки embeddings влияют на recall |
| Chroma collections | `milana_collection`, `user_collection`, `rag_collection` | Dialog memory, user/web docs, RAG | Требует embeddings/chroma здоровья; не task-state |
| Sequential replay cache | `cache.db`, `read_cache/write_cache/@cacher` | Resume/replay детерминированных участков | Последовательные слоты; ломается при изменении порядка вызовов; не task DB |
| save_emb_dialog | `cross_gpt.py:3375+` | Сохранение диалогов/результатов в Milana memory | Асинхронно по смыслу не выделено как state machine; зависит от LLM grouping/embeddings |
| Librarian | `system_tools/librarian.py`, `librarian_search_surface_ok` | Поиск по сохранённой памяти/user/web | Может быть выключен; web-зависим; качество зависит от памяти/embeddings |

**Факт.** `cache.db` — не хранилище состояния задачи, а последовательный replay cache (`id INTEGER PRIMARY KEY, value BLOB`), маркеры `\x00/\x01/\x02`, `cache_counter/left_cache_counter/pending_write_cache_ids`; `README.md` прямо предупреждает, что ручные read/write опасны и ломают resume.

### 2.6 Обработка ошибок и протокола

**Факт.** Протокольные нарушения возвращаются как warning text (`warn_command_text_*`), агент получает их как feedback. При `small_agent_until_protocol` возможна эскалация small→large; опционально bad small turn можно не писать в историю (`small_protocol_drop_error`).

**Факт.** `analyze_protocol` даёт fuzzy-подсказку для unknown command, но не исполняет команду; multiple commands отклоняются. Позиция команды ограничена первыми 5 символами, если не включены `native_func_call` или `allow_command_not_at_start`.

**Факт.** Retry/robustness фрагментированы: есть `text_cutter` fallback на overflow, cache replay, UI error paths, provider-specific backoff (Ollama/OpenAI имеют свои retry-петли), critic retry/reuse dialog, но нет единой task-level state machine с идемпотентными step transitions.

### 2.7 Промпты и роли

**Факт.** System texts локализованы (`lang/ru/system_texts.py`, `lang/en/system_texts.py`) и глобализируются. Есть отдельные situational инструкции для Milana/Ivan, anti-loop блоки, command hints, librarian/GIGO prompts. `start_dialog.py` и `create_executor.py` собирают большие системные промпты, включая роль, задачу, инструменты, формат команд, ограничения.

**Гипотеза.** Для малых моделей большой составной prompt увеличивает риск потери инструкции, ошибочного формата и дрейфа; one-shot режим выиграет от разбиения на короткие специализированные шаблоны по типу шага.

---

## 3. Инвентаризация: что можно переиспользовать

| Компонент | Можно переиспользовать | Как | Риск/ограничение |
|---|---:|---|---|
| Model providers (`model_providers/*`) | Да | Как transport/capability adapters: chat/completions/embeddings, limits, think filter | Разные capabilities (`native_func_call`, `do_chat_construct`, context); нужна нормализация контрактов |
| `tools_selector`/command parsing | Частично | Как legacy command executor или fallback text-mode parser | Сильно завязан на `global_state.tools_commands_dict`, history/caching semantics, agent loop |
| Tool implementations (`default_tools/*`, `system_tools/*`) | Частично/да | Вызывать через адаптер `tool_name + args + context -> structured result` | Многие инструменты возвращают plain text; side effects и формат не унифицированы |
| `chat_manager`/SQLite | Частично | Как storage backend для history/artifacts/events, не как оркестратор | Текущая схема ориентирована на chat messages, не на task DAG/state transitions |
| `rag_constructor`/Chroma | Частично | Как optional retrieval service, не основной state | RAG полезен для recall, но не детерминирован и не заменяет рабочее состояние |
| `gigo/gigo_adv` | Частично | Как отдельный planning step или optional decomposition service | Сейчас вызываются внутри текущего flow; prompt-heavy |
| `critic` | Частично | Как отдельный verification step | Возвращаемая семантика ограничена; нужен нормализованный verdict schema |
| `filesystem/api.py` | Да | Как tool/service для файловых операций и artifact storage | Нужна политика sandbox/permissions/trace |
| `cache.db` | Только как replay/log | Для диагностики/resume совместимых детерминированных участков | **Не использовать** как authoritative task state; sequential slot semantics |
| `librarian/save_emb_dialog` | Частично | Как memory services | Не обязательны для минимального one-shot MVP |

---

## 4. Целевая концепция: One-shot Agentic Execution Architecture

### 4.1 Принципы

1. **Факт/ограничение проблемы:** малые модели ненадёжны в длинных многошаговых диалогах.  
   **Предложение:** каждый LLM call решает один ограниченный подшаг.
2. **Предложение:** модель не “держит цикл”; цикл держит оркестратор.
3. **Предложение:** решение принимает модель, но только в пределах machine-checkable контракта.
4. **Предложение:** состояние живёт вне prompt; prompt получает только нужный срез.
5. **Предложение:** tool results возвращаются в модель через новый независимый запрос с нормализованным observation package.
6. **Предложение:** любой side effect/tool execution логируется как event с idempotency/replay метаданными.
7. **Предложение:** текстовый вывод модели — не истина; истина — валидированный объект решения.

### 4.2 Внешний оркестратор

```mermaid
flowchart TD
    T[Task] --> O[Orchestrator]
    O --> S[(Task State Store)]
    O --> P[Context/Packet Builder]
    P --> M[Model Adapter: one-shot call]
    M --> V[Schema/Protocol Validator]
    V -->|invalid| R[Repair/Retry/Fallback]
    R --> P
    V -->|valid decision| D{Decision}
    D -->|plan/assess| S
    D -->|call_tool| X[Tool Runner]
    D -->|delegate/subtask| Q[Subtask Queue]
    D -->|final| F[Verifier/Critic/Finalizer]
    D -->|ask_user| U[User Interaction]
    X --> N[Normalize Observation]
    N --> S
    Q --> O
    F --> S
    S --> O
```

**Предложение.** Оркестратор — детерминированный state machine. Он выбирает, какой one-shot шаг нужен сейчас: `assess`, `plan`, `select_action`, `call_tool`, `interpret_tool_result`, `verify`, `finalize`, `recover`. Модель не вызывается в бесконечном чате; она получает packet и возвращает decision.

### 4.3 Один one-shot шаг

**Предложение.** Канонический контракт шага:

```json
{
  "step_id": "uuid",
  "task_id": "task-123",
  "step_type": "assess|plan|select_action|interpret_observation|verify|finalize",
  "input": {
    "goal": "...",
    "state_summary": "...",
    "recent_events": [],
    "available_actions": [],
    "constraints": [],
    "budget": {"max_steps": 20, "max_tool_calls": 10}
  },
  "output_schema": "DecisionV1",
  "model_policy": {"temperature": 0, "max_tokens": "...", "timeout": "..."}
}
```

**Предложение.** Канонический ответ модели (JSON-first):

```json
{
  "kind": "assess|plan|tool_call|delegate|final|ask_user|noop",
  "summary": "short rationale",
  "confidence": 0.0,
  "state_patch": {},
  "action": {
    "tool": "search_web",
    "args": {"query": "..."},
    "why": "..."
  },
  "expected_observation": "...",
  "done": false
}
```

**Факт (о текущем состоянии).** Сейчас модель может выдать свободный текст + `!!!command!!!`; команда исполняется немедленно в том же loop. Это проще для текущей реализации, но хуже для валидации и изоляции ошибок.

### 4.4 Что значит “новый независимый запрос” для tool result

**Предложение.** После tool execution оркестратор не “дописывает” сырой вывод в длинный чат как единственный механизм. Он создаёт нормализованный observation package:

```json
{
  "observation_id": "obs-9",
  "tool": "search_web",
  "status": "ok|error|timeout|partial",
  "args": {"query": "Alzheimer drug meta-analysis"},
  "result_digest": "short factual digest",
  "result_artifact_ref": "artifacts/obs-9.json",
  "errors": [],
  "metrics": {"latency_ms": 1234, "bytes": 45678},
  "suggested_next_checks": []
}
```

Следующий one-shot запрос модели получает `state_summary + last_observation + relevant_artifacts`, а не всю простыню логов. Полный raw output сохраняется в artifact store и доступен по ссылке/ID.

**Гипотеза.** Это снизит context poisoning и drift у малых моделей, особенно после шумных web/tool outputs.

---

## 5. State / Memory / Context Architecture

### 5.1 Слои состояния

| Слой | Содержимое | Источник истины | Жизненный цикл | Формат |
|---|---|---|---|---|
| Task State | goal, status, budget, current plan, open subtasks, decisions | Orchestrator/state store | до завершения task | JSON/SQLite |
| Working Memory | последние N events, active hypotheses, pending observation | Orchestrator | короткий, скользящий | JSON |
| Episodic Memory | сохранённые итоги диалогов/результатов | Milana memory/Chroma/SQLite | долгий | text+metadata+embedding |
| Artifacts | raw tool outputs, reports, files, web snapshots | FS/artifact store | task/session/long | files + manifest |
| Replay/Trace | event log, model I/O, validation errors | event store | debug/audit | append-only JSONL/SQLite |

**Факт.** В Milana уже есть аналоги: chat history (`rag_messages`), RAG (`rag_collection`), dialog memory (`milana_collection`), files/results, `cache.db`. Но они не сведены в единую task-state модель.

### 5.2 Что нельзя делать с cache.db

**Факт.** `cache.db` — sequential replay cache; `read_cache`/`write_cache` двигают `cache_counter`, есть маркеры спуска/перезаписи, pending ids. `README.md` предупреждает: ручной read/write ломает resume.

**Предложение.** Не использовать `cache.db` как authoritative state для one-shot. Для one-shot нужен явный state store с ключами, версиями, idempotency keys, event log, статусами шагов. Replay cache можно оставить как debug/resume механизм для совместимых детерминированных вызовов.

### 5.3 Контекстный пакет для малой модели

**Предложение.** В каждый one-shot запрос включать только:
- цель задачи и текущий подшаг;
- компактный state summary (не вся история);
- последний observation/result digest;
- 1-3 релевантных artifact refs;
- список допустимых действий/инструментов;
- жёсткий output schema;
- бюджет/ограничения.

**Предложение.** Не включать по умолчанию: полный chat log, все прошлые tool outputs, длинные RAG dumps, внутренние debug traces. Это устраняет главный источник шума.

### 5.4 State transitions

```mermaid
stateDiagram-v2
    [*] --> New
    New --> Assessing
    Assessing --> Planning
    Planning --> Acting
    Acting --> WaitingTool
    WaitingTool --> Interpreting
    Interpreting --> Assessing
    Interpreting --> Planning
    Interpreting --> Acting
    Interpreting --> Verifying
    Verifying --> Finalizing: pass
    Verifying --> Assessing: fail/rework
    Acting --> Recovering: tool/protocol error
    Recovering --> Assessing
    Recovering --> Failed: budget exhausted
    Finalizing --> Done
    Failed --> [*]
    Done --> [*]
```

---

## 6. Протокол решений модели

### 6.1 Варианты

| Вариант | Плюсы | Минусы | Совместимость с Milana | Подходит для малых моделей |
|---|---|---|---|---|
| Текстовый `!!!command!!!` | Уже реализован, привычен для legacy tools | Хрупкий парсинг, сложно выражать state patch/verify/final | Высокая | Средне/низко |
| Свободный JSON в тексте | Гибко, можно валидировать | Модели часто ломают JSON, нужны repair/retries | Средняя | Средне |
| JSON Schema / structured output | Машинно-проверяемо, однозначно | Не все локальные модели/провайдеры поддерживают строго; нужен fallback | Средняя | Высоко при поддержке |
| Native function calling | Удобно для tool call | Не везде доступно; в Milana уже конвертируется обратно в text markers; слабее для complex decision objects | Средняя | Средне |
| Hybrid: JSON-first + text fallback + command fallback | Лучший баланс миграции и надёжности | Сложнее реализация валидатора/repair | Высокая | Высоко |

### 6.2 Рекомендация

**Предложение.** Использовать **Hybrid**:

1. **Primary:** строгий JSON-объект по схеме `DecisionV1`.
2. **Secondary:** JSON repair/extraction из текста (ограниченный, детерминированный).
3. **Tertiary fallback:** legacy `!!!command!!!` только для простых tool calls в compatibility mode.
4. **Никогда:** free-form “делай что хочешь” без валидируемого action envelope.

### 6.3 Роль difflib

**Факт.** Milana уже использует `difflib.SequenceMatcher` для unknown commands (`cross_gpt.py:4117-4123`).

**Предложение.** В one-shot режиме difflib полезен только как *ограниченный recovery layer*:
- исправление имени инструмента на ближайшее допустимое (`search_web` vs `web_search`) при высоком пороге;
- исправление enum-полей (`tool_call` vs `toolcall`) по whitelist;
- предложение канонического имени в ошибке валидации.

**Предложение.** Difflib **не должен** молча менять аргументы, пути файлов, SQL, URL, shell-команды или смысл решения. Для args допустим только schema validation + explicit repair rules.

### 6.4 Пример схемы решения

```json
{
  "type": "object",
  "required": ["kind", "summary", "done"],
  "properties": {
    "kind": {"enum": ["assess", "plan", "tool_call", "final", "ask_user", "fail"]},
    "summary": {"type": "string"},
    "done": {"type": "boolean"},
    "tool_call": {
      "type": "object",
      "required": ["name", "arguments"],
      "properties": {
        "name": {"type": "string"},
        "arguments": {"type": "object"}
      }
    },
    "final": {"type": "object", "properties": {"answer": {"type": "string"}}},
    "state_patch": {"type": "object"}
  },
  "additionalProperties": false
}
```

---

## 7. Надёжность и контроль ошибок

### 7.1 Классы ошибок

| Класс | Текущее поведение (факт) | Целевое поведение (предложение) |
|---|---|---|
| Invalid command/protocol | `analyze_protocol` warning, feedback в loop | schema validation error + deterministic repair prompt |
| Unknown tool | fuzzy suggestion, no execute | reject; suggest allowed tools; no execution |
| Tool exception | non-system -> `__TOOL_ERROR__`; system may be fatal | normalized observation with `status=error`, error type, retryability |
| Context overflow | `ContextOverflowError`, retry with `text_cutter` in some paths | pre-budgeted packet; overflow => summarize/prune artifacts, not blind cut |
| Empty/invalid model output | provider/ask_model checks, retry loops in places | bounded retries with stricter prompt; fallback model; fail with trace |
| Repeated action/loop | anti-loop prompts, max steps, critic/recreate | orchestrator loop detector by action hash/state hash/budget |
| Partial side effect | limited explicit handling | idempotency keys, tool transaction log, compensation/mark-unknown |

### 7.2 Политика retry

**Предложение.** Разделить retries:

- **Transport retry**: сеть/5xx/429/rate limit — на уровне provider adapter, ограниченно.
- **Format retry**: невалидный JSON/схема — 1-2 repair попытки с тем же state и явной ошибкой.
- **Decision retry**: валидный, но бесполезный/повторяющийся шаг — оркестратор меняет prompt/constraints или завершает с fail.
- **Tool retry**: только для идемпотентных или явно безопасных операций.

**Открытый вопрос.** Нужна классификация side-effectfulness всех существующих tools: read-only / idempotent / non-idempotent.

### 7.3 Идемпотентность

**Предложение.** Каждый tool call получает `task_id`, `step_id`, `action_id`, `idempotency_key`. Оркестратор хранит ledger: `planned -> running -> succeeded/failed/unknown`. При retry проверяет ledger перед повторным side effect.

**Факт.** Текущий `cache.db` частично даёт replay, но не является явным idempotency ledger для tool side effects в новой модели.

---

## 8. Совместимость с небольшими локальными моделями и Ollama

### 8.1 Наблюдаемые факты

**Факт.** Ollama provider (`model_providers/ollama_provider.py`) поддерживает connect, context detection, chat/generate, embeddings, think-tag filtering, retries/backoff, `keep_alive`, `num_ctx`, CPU offload options. `connect()` нормализует URL/model, получает model details, определяет context; есть фильтрация `<think>` при `filter_think_tag`.

**Факт.** OpenAI/llama.cpp providers также реализуют сходный модульный контракт (`connect`, `ask_model`, `ask_model_chat`, `create_embeddings`, flags `token_limit`, `do_chat_construct`, `native_func_call`).

**Факт.** Milana уже имеет dual-model routing: small/large, `purpose='agent'`, `small_agent_until_protocol`, escalation `agent_use_large` (`cross_gpt.py:1722-1758,2053-2074,4375-4414`).

**Факт.** README позиционирует оптимизацию под слабые модели, command leeway, split operator/executor, GIGO, critic, optional small model for simple jobs.

### 8.2 Ограничения малых моделей

**Гипотеза/практический риск.** Малые модели хуже держат:
- длинный форматный контракт;
- много инструментов в одном prompt;
- длинную историю tool outputs;
- строгий JSON без repair;
- многошаговое восстановление после ошибки.

### 8.3 Рекомендации для one-shot + Ollama

**Предложение.**
- **Короткие step-specific prompts**: отдельный шаблон для assess/plan/tool_select/verify.
- **Один допустимый класс действий за шаг**: например, на шаге select_action разрешён только `tool_call` или `final`.
- **Малый tool catalog**: 3-7 релевантных инструментов, не весь реестр.
- **JSON-first, но tolerant reader**: строгая схема + repair pass.
- **Low temperature** для protocol/decision шагов.
- **Small model for narrow steps**: классификация, extraction, summary, rubric check; large model для трудных planning/verification шагов.
- **Observation digesting**: raw web page -> deterministic truncation/extraction -> short digest artifact -> next model call.
- **Think tags**: не полагаться на think; хранить только при debug. Для Ollama использовать existing think filtering/controls осторожно.

**Открытый вопрос.** Какие Ollama модели в целевом профиле реально поддерживают стабильный JSON/schema режим? Нужен capability matrix по конкретным моделям; в репозитории универсального ответа нет.

---

## 9. Проверка на контрольном сценарии: Alzheimer’s research task

### 9.1 Что известно из фактов

**Факт.** README содержит контрольный запрос: мета-исследование по Alzheimer’s, выводы о наиболее вероятной теории, скандалах, заблуждениях, надёжной информации о болезни и лечении; периодические отчёты.

**Факт.** В `data/chats/7ru2g3w0z6v7/log.txt` виден реальный прогон: `situational_assessment=True`, large `gemma3:4b`, small `gemma3:1b`, embeddings `all-minilm:latest`; задача передана в start dialog/GIGO; Ivan получил task и ограниченный набор tools (`delegate_task`, `search_web`, `web_search_links`, `create_report`, `web_page_text`); первый ответ после `--FINAL--` был tool call `!!!search_web!!! Alzheimer’s research and drugs`; `simple_web_search` получил несколько ссылок, часть страниц не извлеклась, часть извлеклась.

**Факт.** В каталоге чата присутствуют `cache.db`, `chatsettings.db`, `chroma_db`, `log.txt`; `results/` как файлы не видны в верхнем уровне из быстрого `find` (только каталог может быть/не быть пустым — не подтверждено содержимое глубже).

### 9.2 Как сценарий должен идти в one-shot архитектуре

```mermaid
sequenceDiagram
    participant O as Orchestrator
    participant M as Model
    participant W as Web/Search Tool
    participant A as Artifact Store
    participant V as Verifier

    O->>M: Step assess (goal, empty state, allowed actions)
    M-->>O: Decision: plan subtasks
    O->>M: Step select_action (subtask: gather sources)
    M-->>O: tool_call search_web
    O->>W: execute search_web
    W-->>O: raw results
    O->>A: save raw + digest
    O->>M: New request: interpret observation (digest only)
    M-->>O: extract claims, gaps, next tool_call web_page_text
    O->>W: fetch pages
    W-->>O: page texts/artifacts
    O->>A: store normalized evidence notes
    O->>M: New request: synthesize evidence matrix
    M-->>O: state_patch with theories/scandals/misconceptions
    O->>V: verification step (coverage, citations, contradictions)
    V-->>O: pass/fail + gaps
    O->>M: finalize or rework
```

### 9.3 Что проверяет этот сценарий

| Требование | Почему важно | Как покрыть в one-shot |
|---|---|---|
| Долгая исследовательская задача | Много источников, шум, риск drift | Task state + evidence artifacts + periodic checkpoints |
| Разделение фактов и гипотез | Медицинская тема, высокий риск галлюцинаций | Evidence schema: claim, source, confidence, contradiction |
| Работа с веб-источниками | Нужны поиск/чтение/отчёты | Tool runner + normalized observations |
| Периодические отчёты | Пользователь просил промежуточные результаты | `report_artifact` tool/step every N milestones |
| Устойчивость к слабой модели | README указывает нестабильность на малых моделях | small packets, verify step, budgets, fallback model |

**Гипотеза.** Текущий Milana flow на слабой модели может терять нить из-за длинного контекста и смешения planning/execution/reporting в одном диалоге. One-shot оркестрация должна улучшить управляемость, но не гарантирует factual correctness без evidence/verification слоя.

**Открытый вопрос.** Нужна ли обязательная human-review точка перед финальным медицинским выводом? Для исследовательского агента это продуктовое/безопасностное решение.

---

## 10. Архитектурные варианты

### Вариант A — Minimal one-shot orchestrator over existing tools

**Суть.** Новый внешний orchestrator, существующие tools/providers, простой JSON decision contract, SQLite/JSONL state store, без больших изменений в RAG/UI.

```mermaid
flowchart LR
    U[User] --> OR[New Orchestrator]
    OR --> LLM[Existing model provider]
    OR --> TR[Existing tool adapters]
    OR --> ST[(task_state.sqlite/jsonl)]
    TR --> ART[(artifacts/)]
```

| Критерий | Оценка |
|---|---|
| Сложность реализации | Низкая/средняя |
| Совместимость с Milana | Высокая |
| Риск | Средний: legacy tools возвращают неструктурированный text |
| Потенциал для малых моделей | Средний/высокий |

**Предложение.** Лучший MVP.

### Вариант B — Structured decision engine + state graph

**Суть.** Формальный graph/state machine: assess/plan/act/observe/verify узлы, typed state, schema-validated transitions, artifact/evidence store.

| Критерий | Оценка |
|---|---|
| Сложность | Средняя/высокая |
| Совместимость | Средняя (нужен слой адаптации) |
| Риск | Средний: сложнее дебажить, но поведение прозрачнее |
| Потенциал | Высокий |

**Предложение.** Целевой вариант после MVP.

### Вариант C — Hybrid

**Суть.** One-shot orchestrator для критических шагов, но legacy Milana dialog/command mode остаётся для совместимости и fallback.

| Критерий | Оценка |
|---|---|
| Сложность | Средняя |
| Совместимость | Очень высокая |
| Риск | Два режима могут расходиться по семантике |
| Потенциал | Высокий при дисциплинированной миграции |

**Предложение.** Практическая migration strategy.

### Вариант D — Aggressive redesign

**Суть.** Полностью заменить Milana dialog loop новой runtime-моделью, unified tool schema, event-sourced state, отдельный planner/executor/verifier.

| Критерий | Оценка |
|---|---|
| Сложность | Высокая |
| Совместимость | Низкая/средняя |
| Риск | Высокий регрессионный риск |
| Потенциал | Очень высокий в долгосрочной перспективе |

**Открытый вопрос.** Стоит ли переписывать ядро до доказательства MVP на реальных задачах?

### Сравнение

| Вариант | Надёжность малых моделей | Инженерная стоимость | Миграционный риск | Рекомендация |
|---|---:|---:|---:|---|
| A | +2 | +2 | +2 | MVP |
| B | +3 | -1 | 0 | Target |
| C | +3 | 0 | +1 | Migration path |
| D | +3 | -3 | -2 | Later / only with evidence |

Шкала: `+3` очень хорошо ... `-3` очень плохо.

---

## 11. Интеграция с существующей Milana

### 11.1 Точки интеграции

**Факт.** Центральные точки: `worker/agent_func/tools_selector/ask_model`, `start_dialog/create_executor/end_dialog`, `chat_manager/rag_constructor`, `initialize_work`, provider modules, tool registries.

**Предложение.** Не встраивать one-shot логику в `agent_func` как ещё одну ветку. Лучше добавить отдельный orchestration layer/module boundary:

- `orchestrator/` или `runtime/one_shot/` (новый код в будущем; сейчас только концепция);
- adapter над `model_providers/*`;
- adapter над tool registry;
- state store (SQLite/JSONL) рядом с chat artifacts;
- compatibility wrapper для legacy `!!!command!!!` tools.

### 11.2 Совместимость

**Предложение.** Сохранить старый режим как `legacy_dialog`. Новый режим — `one_shot`. Переключение по chat setting/feature flag. Общие части: providers, embeddings, filesystem, часть tools, UI logging.

**Открытый вопрос.** Где хранить task state: в `chatsettings.db`, отдельной `task_state.db`, или JSONL в каталоге чата? Для MVP предпочтителен отдельный файл в chat dir, чтобы не ломать существующую схему.

### 11.3 Миграция

1. **MVP:** read-only/low-risk tools, JSON decision schema, observation artifacts, manual run mode.
2. **Phase 2:** tool adapters с нормализованным output, verifier step, budgets/loop detector.
3. **Phase 3:** hybrid integration with Milana UI and chat lifecycle.
4. **Phase 4:** selective replacement of legacy dialog for tasks where one-shot proves better.

---

## 12. Проверка концепции на реальном коде Milana

| Наблюдение кода | Следствие для one-shot |
|---|---|
| `tools_selector` уже отделяет parse/validate/execute/cache | Можно выделить execute/validate части в сервисы, но нужно развязать от `global_state` |
| `analyze_protocol` + difflib уже дают repair hints | Хорошая основа для protocol recovery, но не для silent auto-fix args |
| `ask_model` уже умеет tiering small/large by purpose | Переиспользуемо для step-type routing |
| `cache.db` sequential replay | Оставить для replay; не task state |
| `chat_manager` пишет SQL всегда, vectorize lazily | Хороший паттерн для отделения durable write от expensive enrichment |
| `rag_constructor` строит prompt из summaries+recent+RAG | Можно переиспользовать как retrieval/summarization service, но не как основной state carrier |
| tool outputs — plain strings | Нужен observation normalization layer |
| system tools меняют global flow flags (`stop_agent`, `dialog_state`, `task_delegated`) | В one-shot такие эффекты должны стать явными state transitions/events |

**Открытый вопрос.** Какие system tools (`start_dialog`, `create_executor`, `end_dialogue`) имеют смысл в one-shot режиме? Возможно, их надо заменить orchestration actions, сохранив пользовательскую семантику.

---

## 13. Риски, компромиссы, неизвестные

### Риски

- **Schema brittleness:** малые модели могут часто ломать JSON. Нужен tolerant reader + repair.
- **Over-orchestration:** слишком много мелких шагов увеличит latency и число вызовов.
- **Legacy tool mismatch:** существующие tools возвращают неструктурированный текст, трудно валидировать.
- **False confidence:** структурированный output не означает фактическую правильность.
- **State bloat:** если складывать все observations в state, выигрыш по контексту исчезнет.

### Компромиссы

- **JSON-first vs compatibility:** JSON надёжнее для машины, но legacy text проще для старых моделей/инструментов.
- **Small model vs large model:** small дешевле/быстрее, large надёжнее на планировании и синтезе.
- **Strictness vs progress:** слишком строгая валидация может стопорить задачу; слишком мягкая — пропускать мусор.

### Неизвестные / не найдено

- **Не найдено:** выделенный task-state DB/API для one-shot; текущий `cache.db` не подходит.
- **Не найдено:** единая schema для tool outputs.
- **Не найдено:** формальная классификация tool side effects/idempotency.
- **Не найдено:** бенчмарки малых Ollama моделей на JSON decision compliance в этом репозитории.
- **Открытый вопрос:** как оценивать “агентность” в one-shot режиме без превращения в обычный chain-of-tools.

---

## 14. Рекомендации по следующему шагу

**Предложение.** Следующий шаг после этого отчёта — отдельный design doc/MVP spec (не код в этом задании) со следующими артефактами:

1. **DecisionV1 JSON Schema** + допустимые step types.
2. **TaskState schema** (task, plan, events, observations, artifacts, budgets).
3. **Tool adapter contract**: `invoke(tool, args, ctx) -> Observation`.
4. **Observation normalizer** для web/search/file tools.
5. **Evaluation plan** на Alzheimer scenario: success criteria, evidence coverage, hallucination/protocol error rate, step count, latency.
6. **Capability matrix** Ollama моделей: plain text, JSON, long context, tool-calling, stability.

**Предложение.** MVP-реализация (когда будет разрешена) должна начинаться с read-only исследовательского сценария (search/read/report), без опасных side effects.

---

## 15. Приложения

### A. Глоссарий

- **One-shot step** — один независимый вызов модели с ограниченным входом и валидируемым выходом.
- **Orchestrator** — внешний детерминированный код, управляющий state machine и tool execution.
- **Observation** — нормализованный результат инструмента/среды, возвращаемый в следующий one-shot запрос.
- **State patch** — структурированное изменение task state, предложенное моделью и принятое оркестратором после валидации.
- **Replay cache** — текущий `cache.db`; полезен для воспроизведения последовательных вызовов, не authoritative state.
- **Legacy command mode** — текущий Milana протокол `!!!command!!!args`.

### B. Ключевые ссылки на код

- Agent loop/state: `cross_gpt.py:27-90`, `4337-4422`, `4491-4548`.
- Model call/tiering/modes: `cross_gpt.py:1722-1758`, `2046-2296`.
- Command protocol/dispatch: `cross_gpt.py:3917-4335`, `4021-4147`.
- Cache/replay: `cross_gpt.py:260-502`; `README.md` warning around `read_cache/write_cache`.
- Chat/history: `chat_manager.py:4-196`.
- RAG: `rag_constructor.py:9-517`.
- Providers: `model_providers/ollama_provider.py`, `model_providers/openai_provider.py`, `model_providers/llama_cpp_provider.py`.
- Flow control tools: `system_tools/ivan/start_dialog.py`, `system_tools/milana/create_executor.py`, `system_tools/milana/end_dialog.py`, `system_tools/skip.py`.
- Alzheimer scenario: `README.md` (demo/request), `data/chats/7ru2g3w0z6v7/log.txt`.

### C. Контрольный чеклист для будущего MVP

- [ ] State store отделён от prompt/history.
- [ ] Каждый model call валидируется по schema.
- [ ] Tool outputs нормализуются в observations/artifacts.
- [ ] Есть budgets: steps, tool calls, retries, time.
- [ ] Есть loop detector по action/state hash.
- [ ] Есть idempotency policy по классам tools.
- [ ] Есть compatibility mode для legacy `!!!command!!!`.
- [ ] Alzheimer scenario проходит с evidence/report artifacts и trace.
