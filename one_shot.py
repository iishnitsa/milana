#!/usr/bin/env python3
"""
Experimental one-shot pipeline stand for Milana.

Architecture:
- One agent and one application-owned system loop.
- No agent hierarchy, no second agent, no model-driven dispatcher.
- Each model call is a narrow one-shot operation with its own result format.
- The application owns state, stage order, tool calls, budgets and retries.
- Ollama is used directly; cross_gpt.ask_model is never used by the stand.
- Reports, state, prompts, raw tool results and logs live in an isolated chat folder.

All experiment settings are variables in the configuration block below.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib
import json
import re
import shutil
import sqlite3
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol
from urllib.parse import urlparse


# ============================
# User-editable experiment configuration
# ============================

PROJECT_DIR = Path(__file__).resolve().parent
WORKING_DIR = PROJECT_DIR

# Dedicated chat sandbox: CHATS_ROOT is inside WORKING_DIR; existing folder is recreated.
CHATS_ROOT = WORKING_DIR / "data" / "chats_one_shot"
CHAT_FOLDER_NAME = "alzheimers_meta_study"

TASK = (
    "perform a meta-study on the entire study of alzheimer's and drugs for this disease, "
    "draw conclusions about what alzheimer's is according to the most likely theory "
    "(this can be found out by comparing many works), about scandals, about misconceptions, "
    "etc., in order to get the most reliable information about what alzheimer's is and how "
    "to treat it; periodically make reports on the information found and the conclusions drawn"
)

# Ollama connection. No cross_gpt.ask_model in this stand.
OLLAMA_CONFIG = {
    "base_url": "http://localhost:11434",
    "timeout": 120,
    "keep_alive": "5m",
}

# Different prompts can use different Ollama models; this is still one agent/cycle.
DEFAULT_MODEL = "gemma3:4b"
MODEL_FOR_PROMPT = {
    "task_analysis": DEFAULT_MODEL,
    "decomposition": DEFAULT_MODEL,
    "operation_plan": DEFAULT_MODEL,
    "search_query": DEFAULT_MODEL,
    "tool_arguments": DEFAULT_MODEL,
    "interpret_tool_result": DEFAULT_MODEL,
    "extract_facts": DEFAULT_MODEL,
    "compare_sources": DEFAULT_MODEL,
    "synthesize": DEFAULT_MODEL,
    "verify": DEFAULT_MODEL,
    "final_answer": DEFAULT_MODEL,
}

MODEL_PARAMS = {
    "temperature": 0.2,
    "num_predict": 1536,
    "num_ctx": 8192,
}

# Tool calls are chosen by the application; model only prepares arguments when asked.
TOOL_CONFIG = {
    "web_search": {"enabled": True, "max_results": 8},
    "url_search": {"enabled": True, "max_results": 8},
    "fetch_url": {"enabled": True, "max_chars": 12000},
    "create_report": {"enabled": True},
    "end_dialog": {"enabled": True},
}

# The application decides when to write reports; the model never chooses this.
WRITE_PROGRESS_REPORT = True
WRITE_FINAL_REPORT = True

LIMITS = {
    "max_steps": 24,
    "max_retries_per_prompt": 1,
    "max_tool_calls": 12,
    "max_same_action": 3,
    "max_raw_tool_chars": 24000,
}


@dataclass
class ModelConfig:
    name: str
    base_url: str = OLLAMA_CONFIG["base_url"]
    timeout: int = OLLAMA_CONFIG["timeout"]
    keep_alive: str = OLLAMA_CONFIG["keep_alive"]
    params: Dict[str, Any] = field(default_factory=lambda: dict(MODEL_PARAMS))


# Add or override entries here for per-model URLs, timeouts or params, e.g.:
# MODEL_CONFIGS["gemma3:1b"] = ModelConfig("gemma3:1b", params={"temperature": 0, "num_ctx": 4096})
MODEL_CONFIGS = {
    "default": ModelConfig(DEFAULT_MODEL),
}

for _prompt_name, _model_name in MODEL_FOR_PROMPT.items():
    MODEL_CONFIGS.setdefault(_model_name, ModelConfig(_model_name))


# ============================
# State
# ============================


@dataclass
class Observation:
    observation_id: str
    tool: str
    status: str  # ok|empty|error|partial
    args: Dict[str, Any]
    digest: str
    raw_ref: Optional[str] = None
    error: Optional[str] = None
    metrics: Dict[str, Any] = field(default_factory=dict)
    raw_text: str = ""

    def to_prompt_obj(self) -> Dict[str, Any]:
        return {
            "observation_id": self.observation_id,
            "tool": self.tool,
            "status": self.status,
            "args": self.args,
            "digest": self.digest,
            "raw_ref": self.raw_ref,
            "error": self.error,
            "metrics": self.metrics,
        }


@dataclass
class Event:
    event_id: str
    ts: float
    kind: str
    payload: Dict[str, Any]


@dataclass
class TaskState:
    task_id: str
    goal: str
    status: str = "new"  # new|running|waiting_user|done|failed
    step_count: int = 0
    tool_calls: int = 0
    retries: int = 0
    facts: List[Dict[str, Any]] = field(default_factory=list)
    source_notes: List[Dict[str, Any]] = field(default_factory=list)
    stage_results: Dict[str, Any] = field(default_factory=dict)
    reports: List[str] = field(default_factory=list)
    observations: List[Observation] = field(default_factory=list)
    events: List[Event] = field(default_factory=list)
    action_hashes: Dict[str, int] = field(default_factory=dict)
    final_answer: Optional[str] = None
    error: Optional[str] = None

@dataclass
class PromptResult:
    prompt_name: str
    system_prompt: str
    context: Dict[str, Any]
    model_name: str
    output_format: str
    raw_text: str
    parsed: Any
    valid: bool
    validation_error: Optional[str]
    elapsed_seconds: float
    attempt: int = 0


class OllamaChatAdapter:
    """Direct Ollama /api/chat adapter. No Milana runtime imports."""

    def __init__(self, config: ModelConfig):
        self.config = config
        self.url = f"{config.base_url.rstrip('/')}/api/chat"

    def complete(self, system_prompt: str, user_context: Dict[str, Any]) -> str:
        import requests  # optional only when real stand runs

        payload = {
            "model": self.config.name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_context, ensure_ascii=False, indent=2)},
            ],
            "stream": False,
            "keep_alive": self.config.keep_alive,
            "options": dict(self.config.params),
        }
        response = requests.post(self.url, json=payload, timeout=self.config.timeout)
        response.raise_for_status()
        data = response.json()
        message = data.get("message", {})
        if isinstance(message, dict):
            content = message.get("content", "")
        else:
            content = str(message)
        content = str(content or "").strip()
        if not content:
            raise RuntimeError("empty model response")
        return content


class ModelAdapter(Protocol):
    def complete(self, system_prompt: str, user_context: Dict[str, Any]) -> str:
        """Return raw model text for one narrowly scoped prompt."""


class Tool(Protocol):
    name: str
    description: str
    input_schema: Dict[str, Any]

    def run(self, args: Dict[str, Any], ctx: "RunContext") -> Observation:
        ...


class ChatSandbox:
    """Dedicated chat folder with guarded cleanup and structured artifacts."""

    def __init__(self, root: Path, name: str):
        self.root = root.resolve()
        work = WORKING_DIR.resolve()
        if self.root != work and work not in self.root.parents:
            raise RuntimeError("CHATS_ROOT must be inside WORKING_DIR")
        if self.root == work:
            raise RuntimeError("CHATS_ROOT must not be WORKING_DIR")
        self.name = Path(name).name
        if not self.name or self.name in {".", ".."}:
            raise RuntimeError("unsafe chat folder name")
        self.path = (self.root / self.name).resolve()
        if self.path.parent != self.root:
            raise RuntimeError("unsafe chat path: must be a direct child of CHATS_ROOT")
        if self.path == self.root or self.path == work:
            raise RuntimeError("refusing to delete root/working directory")

    def reset(self) -> None:
        if self.path.exists():
            shutil.rmtree(self.path)
        self.path.mkdir(parents=True, exist_ok=True)
        for sub in (
            "files",
            "reports",
            "tool_results",
            "intermediate",
            "model_calls",
            "logs",
            "chroma_db",
        ):
            (self.path / sub).mkdir(parents=True, exist_ok=True)
        (self.path / "log.txt").write_text("", encoding="utf-8")

    def resolve(self, relative: str) -> Path:
        target = (self.path / relative).resolve()
        if target != self.path and self.path not in target.parents:
            raise RuntimeError(f"path escapes chat sandbox: {relative}")
        return target

    def write_text(self, relative: str, text: str) -> str:
        target = self.resolve(relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        return str(target)

    def write_json(self, relative: str, obj: Any) -> str:
        return self.write_text(relative, json.dumps(obj, ensure_ascii=False, indent=2))


class DefaultToolEnvironment:
    """Point imported default tools at the isolated chat folder only.

    Default tools import cross_gpt globals. We redirect those globals to the
    sandbox so no existing chat, cache.db or settings.db is touched.
    """

    def __init__(self, sandbox: ChatSandbox):
        self.sandbox = sandbox
        self.cache_path = sandbox.path / "cache.db"

    def setup(self) -> None:
        conn = sqlite3.connect(self.cache_path)
        try:
            conn.execute("CREATE TABLE IF NOT EXISTS cache (id INTEGER PRIMARY KEY, value BLOB)")
            next_id = int(conn.execute("SELECT COALESCE(MAX(id), 0) + 1 FROM cache").fetchone()[0])
            conn.commit()
        finally:
            conn.close()

        import cross_gpt

        cross_gpt.chat_path = str(self.sandbox.path)
        cross_gpt.cache_path = str(self.cache_path)
        cross_gpt.cache_can_write = False
        cross_gpt.cache_counter = next_id
        cross_gpt.left_cache_counter = 0
        cross_gpt.pending_write_cache_ids = []
        cross_gpt.is_print_log = False
        cross_gpt.is_save_log = True

        def reject_ask_model(*args: Any, **kwargs: Any) -> None:
            raise RuntimeError("cross_gpt.ask_model is forbidden in the one-shot stand")

        cross_gpt.ask_model = reject_ask_model

    def import_tool(self, module_name: str):
        self.setup()
        module = importlib.import_module(module_name)
        # Some modules bind these names at import time; refresh them for safety.
        for name in ("chat_path", "cache_path"):
            if hasattr(module, name):
                setattr(module, name, str(self.sandbox.path) if name == "chat_path" else str(self.cache_path))
        if hasattr(module, "text_cutter"):
            module.text_cutter = lambda text, cut_message=False: clip_text(text, int(LIMITS["max_raw_tool_chars"]))
        return module

    def call(self, module_name: str, func_name: str, text: str) -> Any:
        module = self.import_tool(module_name)
        func = getattr(module, func_name)
        if not hasattr(func, "attr_names"):
            func("")  # default tools initialize their message templates on first call
        return func(text)


@dataclass
class RunContext:
    task_id: str
    step_id: str
    sandbox: ChatSandbox


# ============================
# English one-shot prompts (fixed application-owned stages)
# ============================

PROMPT_TASK_ANALYSIS = '''You perform a bounded task-analysis operation in the Milana one-shot stand.

Analyze the user request and describe only its requirements. Do not choose tools. Do not call tools. Do not decide which system stage should run next. Do not manage application state. Do not invent requirements the user did not state.

Extract:
1. The main goal.
2. Specific requirements.
3. Constraints and preferences.
4. Expected result.
5. Only genuinely important ambiguities or missing information. If there are none, write NONE.

Reply exactly in this format:
GOAL:
One short sentence.

REQUIREMENTS:
- one requirement per line

CONSTRAINTS:
- one constraint per line

EXPECTED_RESULT:
What the user should receive.

AMBIGUITIES:
NONE or one ambiguity per line'''

PROMPT_DECOMPOSITION = '''You perform task decomposition in the Milana one-shot stand.

Input: analyzed user goal, requirements and constraints. Split the work into the minimal meaningful subtasks needed for the result. Each subtask must have a concrete meaning. Do not create artificial or duplicated subtasks. Do not include application technical actions. Do not choose tools. Do not assign prompts. Do not control the system cycle.

For each subtask provide its goal, required information and sufficient result. If decomposition is unnecessary, reply exactly: NO_DECOMPOSITION.

Reply exactly in this format:
SUBTASK 1:
GOAL:
REQUIRED_INFORMATION:
EXPECTED_RESULT:

SUBTASK 2:
GOAL:
REQUIRED_INFORMATION:
EXPECTED_RESULT:'''

PROMPT_OPERATION_PLAN = '''You plan one specific assigned operation in the Milana one-shot stand. The application has already decided which operation to perform; do not choose the global next step.

Analyze the assigned operation goal and prepare a short practical plan. State which aspects must be investigated, which information is needed, which questions must be closed, and what criteria mean the operation is sufficiently complete. Do not choose tools. Do not change the overall task. Do not perform actions.

Reply exactly in this format:
OPERATION_GOAL:
ASPECTS:
- one aspect per line
REQUIRED_INFORMATION:
- one item per line
QUESTIONS_TO_RESOLVE:
- one question per line
COMPLETION_CRITERIA:
- one criterion per line'''

PROMPT_SEARCH_QUERY = '''You prepare a web-search query for a tool already chosen by the application.

Formulate one query that is likely to find relevant and useful sources for the stated research question. Consider the operation goal, specific question, required aspects, time limits and source type if provided. Do not answer the research question. Do not claim that search has already been performed. Do not add explanations. Do not choose tools.

Return only the ready search query.'''

PROMPT_TOOL_ARGUMENTS = '''You prepare arguments for one specific Milana tool already chosen by the application.

Use only the specified tool. Do not suggest other tools. Do not invent missing facts. Do not insert values that cannot be justified by the provided context. Follow the provided parameter format. If a required value is absent, write MISSING. Do not perform the tool call. Do not claim the tool was called.

Return only parameter values in this format:
URL:
https://...'''

PROMPT_INTERPRET_TOOL_RESULT = '''You analyze a result already produced by a tool in the Milana one-shot stand.

Input: operation goal, tool call parameters, tool result and source metadata. Determine what information the result actually contains and how useful it is for the operation. Do not invent missing data. Do not treat content as reliable merely because a tool returned it. Separate facts from assumptions. Account for errors, incompleteness and limitations. Do not choose the next tool or system stage.

Reply exactly in this format:
RESULT_SUMMARY:
USEFUL_INFORMATION:
- one item per line
LIMITATIONS:
- one item per line
RELEVANCE:
RELIABLE_FINDINGS:
- one item per line'''

PROMPT_EXTRACT_FACTS = '''You extract facts from the provided material.

For each fact provide the claim, supporting evidence or quote, source, date/time context if present, and limitations. Use only the provided material. Do not add knowledge from model memory. Do not turn author assumptions into established facts. Preserve important caveats. Do not merge different claims. Do not invent links or quotes. If the material contains no useful facts, say NO_FACTS.

Reply exactly in this format:
FACT 1:
CLAIM:
EVIDENCE:
SOURCE:
DATE:
LIMITATIONS:

FACT 2:
CLAIM:
EVIDENCE:
SOURCE:
DATE:
LIMITATIONS:'''

PROMPT_COMPARE_SOURCES = '''You compare information from several provided sources.

Determine which claims are confirmed by multiple sources, which appear in only one source, where sources contradict each other, which differences may be explained by date, methodology or context, and which conclusions cannot yet be made. Do not resolve contradictions artificially. Do not choose a convenient version without sufficient grounds. Do not treat source count as the only quality criterion. Do not use external information absent from the input.

Reply exactly in this format:
CONSISTENT_FINDINGS:
- one item per line
UNIQUE_FINDINGS:
- one item per line
CONTRADICTIONS:
- one item per line
POSSIBLE_EXPLANATIONS:
- one item per line
UNRESOLVED_ISSUES:
- one item per line'''

PROMPT_SYNTHESIZE = '''You synthesize information for the Milana one-shot stand.

Input: user goal, requirements, extracted facts, source comparison and limitations. Prepare a coherent material that answers the task. Use only provided information. Do not add unconfirmed facts. Do not hide substantial contradictions. Distinguish established findings from interpretations. Respect user requirements. Do not repeat the same idea. Preserve limitations and caveats. Do not draw conclusions beyond available data. Do not invent sources. Do not claim verification unless verification results were provided. Do not manage further execution.

Return the finished substantive material only.'''

PROMPT_VERIFY = '''You verify prepared material against the original user task.

Check whether the answer addresses the request, requirements are fulfilled, significant aspects are missing, claims are unsupported, internal contradictions exist, source limitations are reflected, and repetitions or logic errors are present. Do not rewrite the whole material unnecessarily. Do not add new facts. Do not call tools. Do not choose further system actions.

Reply exactly in this format:
PASSED:
- one criterion per line
ISSUES:
- one issue per line, or NONE
UNSUPPORTED_CLAIMS:
- one claim per line, or NONE
MISSING_REQUIREMENTS:
- one requirement per line, or NONE
OVERALL_ASSESSMENT:
Short assessment'''

PROMPT_FINAL_ANSWER = '''You prepare the final answer for the Milana user.

Use the original request, verified material and prior stage results. Produce an answer that directly addresses the request, contains no internal technical details, invents no facts or sources, preserves important caveats, has a clear structure, is not overloaded, and matches the language and format of the original request. Do not claim actions that are not confirmed by prior stages.

Return only the finished answer.'''


# ============================
# Utilities
# ============================


def now_ts() -> float:
    return time.time()


def uid(prefix: str = "") -> str:
    return f"{prefix}{uuid.uuid4().hex[:12]}"


def stable_hash(obj: Any) -> str:
    data = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()[:16]


def clip_text(text: str, limit: int = 1200) -> str:
    text = str(text or "")
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 20)] + "\n...[truncated]..."


def append_jsonl(path: Optional[Path], obj: Dict[str, Any]) -> None:
    if not path:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


# ============================
# Narrow parsers for individual prompts
# ============================


class PromptValidationError(ValueError):
    pass


FIELD_PATTERNS = {
    "goal": r"(?mi)^GOAL:\s*(.*)$",
    "requirements": r"(?ms)^REQUIREMENTS:\s*(.*?)(?=^CONSTRAINTS:|^EXPECTED_RESULT:|^AMBIGUITIES:|\Z)",
    "constraints": r"(?ms)^CONSTRAINTS:\s*(.*?)(?=^EXPECTED_RESULT:|^AMBIGUITIES:|\Z)",
    "expected_result": r"(?ms)^EXPECTED_RESULT:\s*(.*?)(?=^AMBIGUITIES:|\Z)",
    "ambiguities": r"(?ms)^AMBIGUITIES:\s*(.*?)\Z",
    "operation_goal": r"(?mi)^OPERATION_GOAL:\s*(.*)$",
    "aspects": r"(?ms)^ASPECTS:\s*(.*?)(?=^REQUIRED_INFORMATION:|^QUESTIONS_TO_RESOLVE:|^COMPLETION_CRITERIA:|\Z)",
    "required_information": r"(?ms)^REQUIRED_INFORMATION:\s*(.*?)(?=^QUESTIONS_TO_RESOLVE:|^COMPLETION_CRITERIA:|\Z)",
    "questions_to_resolve": r"(?ms)^QUESTIONS_TO_RESOLVE:\s*(.*?)(?=^COMPLETION_CRITERIA:|\Z)",
    "completion_criteria": r"(?ms)^COMPLETION_CRITERIA:\s*(.*?)\Z",
    "result_summary": r"(?ms)^RESULT_SUMMARY:\s*(.*?)(?=^USEFUL_INFORMATION:|^LIMITATIONS:|^RELEVANCE:|^RELIABLE_FINDINGS:|\Z)",
    "useful_information": r"(?ms)^USEFUL_INFORMATION:\s*(.*?)(?=^LIMITATIONS:|^RELEVANCE:|^RELIABLE_FINDINGS:|\Z)",
    "limitations": r"(?ms)^LIMITATIONS:\s*(.*?)(?=^RELEVANCE:|^RELIABLE_FINDINGS:|\Z)",
    "relevance": r"(?ms)^RELEVANCE:\s*(.*?)(?=^RELIABLE_FINDINGS:|\Z)",
    "reliable_findings": r"(?ms)^RELIABLE_FINDINGS:\s*(.*?)\Z",
    "fact_claim": r"(?ms)^CLAIM:\s*(.*?)(?=^EVIDENCE:|^SOURCE:|^DATE:|^LIMITATIONS:|\Z)",
    "fact_evidence": r"(?ms)^EVIDENCE:\s*(.*?)(?=^SOURCE:|^DATE:|^LIMITATIONS:|\Z)",
    "fact_source": r"(?ms)^SOURCE:\s*(.*?)(?=^DATE:|^LIMITATIONS:|\Z)",
    "fact_date": r"(?ms)^DATE:\s*(.*?)(?=^LIMITATIONS:|\Z)",
    "fact_limitations": r"(?ms)^LIMITATIONS:\s*(.*?)\Z",
    "consistent_findings": r"(?ms)^CONSISTENT_FINDINGS:\s*(.*?)(?=^UNIQUE_FINDINGS:|^CONTRADICTIONS:|^POSSIBLE_EXPLANATIONS:|^UNRESOLVED_ISSUES:|\Z)",
    "unique_findings": r"(?ms)^UNIQUE_FINDINGS:\s*(.*?)(?=^CONTRADICTIONS:|^POSSIBLE_EXPLANATIONS:|^UNRESOLVED_ISSUES:|\Z)",
    "contradictions": r"(?ms)^CONTRADICTIONS:\s*(.*?)(?=^POSSIBLE_EXPLANATIONS:|^UNRESOLVED_ISSUES:|\Z)",
    "possible_explanations": r"(?ms)^POSSIBLE_EXPLANATIONS:\s*(.*?)(?=^UNRESOLVED_ISSUES:|\Z)",
    "unresolved_issues": r"(?ms)^UNRESOLVED_ISSUES:\s*(.*?)\Z",
    "passed": r"(?ms)^PASSED:\s*(.*?)(?=^ISSUES:|^UNSUPPORTED_CLAIMS:|^MISSING_REQUIREMENTS:|^OVERALL_ASSESSMENT:|\Z)",
    "issues": r"(?ms)^ISSUES:\s*(.*?)(?=^UNSUPPORTED_CLAIMS:|^MISSING_REQUIREMENTS:|^OVERALL_ASSESSMENT:|\Z)",
    "unsupported_claims": r"(?ms)^UNSUPPORTED_CLAIMS:\s*(.*?)(?=^MISSING_REQUIREMENTS:|^OVERALL_ASSESSMENT:|\Z)",
    "missing_requirements": r"(?ms)^MISSING_REQUIREMENTS:\s*(.*?)(?=^OVERALL_ASSESSMENT:|\Z)",
    "overall_assessment": r"(?ms)^OVERALL_ASSESSMENT:\s*(.*?)\Z",
}


def clean_lines(text: str) -> List[str]:
    out = []
    for raw in (text or "").splitlines():
        line = raw.strip(" \t\r\n-*")
        if not line or line.upper() == "NONE":
            continue
        out.append(line)
    return out


def parse_fields(text: str, required: List[str]) -> Dict[str, str]:
    result: Dict[str, str] = {}
    for key in required:
        pattern = FIELD_PATTERNS.get(key)
        if not pattern:
            raise PromptValidationError(f"no parser for field {key}")
        match = re.search(pattern, text)
        if not match:
            raise PromptValidationError(f"missing field {key.upper()}")
        result[key] = match.group(1).strip()
    return result


def parse_search_query(text: str) -> str:
    query = text.strip()
    query = re.sub(r"^(QUERY|SEARCH_QUERY|SEARCH QUERY):\s*", "", query, flags=re.IGNORECASE)
    query = query.strip().strip('"').strip("'")
    if not query:
        raise PromptValidationError("empty search query")
    return query


def parse_tool_args(text: str) -> Dict[str, Any]:
    data = text.strip()
    try:
        obj = json.loads(data)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    parsed: Dict[str, Any] = {}
    for key, value in re.findall(r"(?mi)^([A-Z_][A-Z0-9_]*):\s*(.*)$", data):
        parsed[key.lower()] = value.strip()
    simple = re.findall(r"(?mi)^(?:ARGUMENT|PARAM|PARAMETER)\s*\d+:\s*(.*)$", data)
    if simple:
        parsed = {"value": " ".join(simple)}
    if not parsed:
        raise PromptValidationError("cannot parse tool arguments")
    return parsed


def parse_facts(text: str) -> List[Dict[str, Any]]:
    if "NO_FACTS" in (text or "").upper():
        return []
    facts: List[Dict[str, Any]] = []
    blocks = re.split(r"(?mi)^FACT\s+\d+:\s*$", text)
    for block in blocks[1:]:
        fields = parse_fields(
            block,
            ["fact_claim", "fact_evidence", "fact_source", "fact_date", "fact_limitations"],
        )
        if fields["fact_claim"]:
            facts.append(
                {
                    "claim": fields["fact_claim"],
                    "evidence": fields["fact_evidence"],
                    "source": fields["fact_source"],
                    "date": fields["fact_date"],
                    "limitations": fields["fact_limitations"],
                }
            )
    if not facts:
        raise PromptValidationError("no FACT blocks found")
    return facts


def validate_prompt_result(prompt_name: str, raw_text: str) -> Any:
    if prompt_name == "task_analysis":
        fields = parse_fields(raw_text, ["goal", "requirements", "constraints", "expected_result", "ambiguities"])
        return {
            "goal": fields["goal"],
            "requirements": clean_lines(fields["requirements"]),
            "constraints": clean_lines(fields["constraints"]),
            "expected_result": fields["expected_result"],
            "ambiguities": clean_lines(fields["ambiguities"]),
        }
    if prompt_name == "decomposition":
        if "NO_DECOMPOSITION" in raw_text.upper():
            return []
        subs: List[Dict[str, Any]] = []
        for block in re.split(r"(?mi)^SUBTASK\s+\d+:\s*$", raw_text)[1:]:
            fields = parse_fields(block, ["goal", "required_information", "expected_result"])
            subs.append(fields)
        if not subs:
            raise PromptValidationError("no SUBTASK blocks found")
        return subs
    if prompt_name == "operation_plan":
        fields = parse_fields(raw_text, ["operation_goal", "aspects", "required_information", "questions_to_resolve", "completion_criteria"])
        return {k: (clean_lines(v) if k not in {"operation_goal"} else v) for k, v in fields.items()}
    if prompt_name == "search_query":
        return parse_search_query(raw_text)
    if prompt_name == "tool_arguments":
        return parse_tool_args(raw_text)
    if prompt_name == "interpret_tool_result":
        fields = parse_fields(raw_text, ["result_summary", "useful_information", "limitations", "relevance", "reliable_findings"])
        return {k: clean_lines(v) for k, v in fields.items()}
    if prompt_name == "extract_facts":
        return parse_facts(raw_text)
    if prompt_name == "compare_sources":
        fields = parse_fields(raw_text, ["consistent_findings", "unique_findings", "contradictions", "possible_explanations", "unresolved_issues"])
        return {k: clean_lines(v) for k, v in fields.items()}
    if prompt_name == "verify":
        fields = parse_fields(raw_text, ["passed", "issues", "unsupported_claims", "missing_requirements", "overall_assessment"])
        return {k: (fields[k] if k == "overall_assessment" else clean_lines(fields[k])) for k in fields}
    if prompt_name in {"synthesize", "final_answer"}:
        text = raw_text.strip()
        if not text:
            raise PromptValidationError("empty answer")
        return text
    raise PromptValidationError(f"unknown prompt: {prompt_name}")


# ============================
# Orchestrator
# ============================


class Orchestrator:
    """One agent, one system loop. The application owns stage transitions."""

    def __init__(
        self,
        models: Dict[str, ModelAdapter],
        tools: List[Tool],
        sandbox: ChatSandbox,
        *,
        limits: Optional[Dict[str, int]] = None,
    ):
        self.models = models
        self.tools = {t.name: t for t in tools}
        self.sandbox = sandbox
        self.limits = dict(LIMITS)
        if limits:
            self.limits.update(limits)
        self.prompt_results: List[PromptResult] = []
        self.log_path = self.sandbox.path / "logs" / "execution.jsonl"
        self.state_path = self.sandbox.path / "state.json"

    def log(self, state: TaskState, kind: str, payload: Dict[str, Any]) -> None:
        event = Event(event_id=uid("evt_"), ts=now_ts(), kind=kind, payload=payload)
        state.events.append(event)
        append_jsonl(self.log_path, {"event_id": event.event_id, "ts": event.ts, "kind": kind, "task_id": state.task_id, **payload})
        self.sandbox.write_json("state.json", self.serialize_state(state))

    def serialize_state(self, state: TaskState) -> Dict[str, Any]:
        return {
            "task_id": state.task_id,
            "goal": state.goal,
            "status": state.status,
            "step_count": state.step_count,
            "tool_calls": state.tool_calls,
            "retries": state.retries,
            "facts": state.facts,
            "source_notes": state.source_notes,
            "stage_results": state.stage_results,
            "reports": state.reports,
            "observations": [o.to_prompt_obj() for o in state.observations],
            "action_hashes": state.action_hashes,
            "final_answer": state.final_answer,
            "error": state.error,
            "events": [dataclasses.asdict(e) for e in state.events],
            "prompt_results": [dataclasses.asdict(r) for r in self.prompt_results],
        }

    def run_prompt(
        self,
        state: TaskState,
        prompt_name: str,
        system_prompt: str,
        context: Dict[str, Any],
        *,
        output_format: str,
        model_name: Optional[str] = None,
    ) -> Any:
        if state.step_count >= int(self.limits["max_steps"]):
            raise RuntimeError("budget_exceeded:max_steps")
        model_name = model_name or MODEL_FOR_PROMPT.get(prompt_name, DEFAULT_MODEL)
        adapter = (
            self.models.get(model_name)
            or self.models.get(DEFAULT_MODEL)
            or next(iter(self.models.values()), None)
        )
        if adapter is None:
            raise RuntimeError("no model adapter configured")
        reason: Optional[str] = None
        for attempt in range(int(self.limits["max_retries_per_prompt"]) + 1):
            retry_ctx = dict(context)
            if reason:
                retry_ctx["validation_error"] = reason
                retry_ctx["retry_attempt"] = attempt
            started = time.monotonic()
            raw_text = adapter.complete(system_prompt, retry_ctx)
            elapsed = time.monotonic() - started
            try:
                parsed = validate_prompt_result(prompt_name, raw_text)
                result = PromptResult(
                    prompt_name=prompt_name,
                    system_prompt=system_prompt,
                    context=retry_ctx,
                    model_name=model_name,
                    output_format=output_format,
                    raw_text=raw_text,
                    parsed=parsed,
                    valid=True,
                    validation_error=None,
                    elapsed_seconds=elapsed,
                    attempt=attempt,
                )
                state.step_count += 1
                self.prompt_results.append(result)
                self.log(state, "prompt_result", dataclasses.asdict(result))
                self.dump_prompt(result)
                return parsed
            except Exception as e:
                reason = str(e)
                state.retries += 1
                result = PromptResult(
                    prompt_name=prompt_name,
                    system_prompt=system_prompt,
                    context=retry_ctx,
                    model_name=model_name,
                    output_format=output_format,
                    raw_text=raw_text,
                    parsed=None,
                    valid=False,
                    validation_error=reason,
                    elapsed_seconds=elapsed,
                    attempt=attempt,
                )
                self.prompt_results.append(result)
                self.log(state, "prompt_validation_error", dataclasses.asdict(result))
                self.dump_prompt(result)
                state.step_count += 1
                if state.step_count >= int(self.limits["max_steps"]):
                    break
        raise RuntimeError(f"prompt_failed:{prompt_name}:{reason}")

    def dump_prompt(self, result: PromptResult) -> None:
        idx = len(self.prompt_results)
        self.sandbox.write_json(
            f"model_calls/{idx:03d}_{result.prompt_name}_attempt{result.attempt}.json",
            dataclasses.asdict(result),
        )

    def check_action(self, state: TaskState, name: str, args: Dict[str, Any]) -> Optional[str]:
        signature = {"tool": name, "args": args}
        ah = stable_hash(signature)
        state.action_hashes[ah] = state.action_hashes.get(ah, 0) + 1
        if state.action_hashes[ah] > int(self.limits["max_same_action"]):
            return f"loop_detected:{name}:{ah}"
        if state.tool_calls >= int(self.limits["max_tool_calls"]):
            return "budget_exceeded:max_tool_calls"
        return None

    def call_tool(self, state: TaskState, name: str, args: Dict[str, Any]) -> Observation:
        problem = self.check_action(state, name, args)
        if problem:
            state.status = "failed"
            state.error = problem
            self.log(state, "task_fail", {"error": problem})
            return Observation(uid("obs_"), name, "error", args, problem, error=problem)
        tool = self.tools[name]
        ctx = RunContext(task_id=state.task_id, step_id=uid("step_"), sandbox=self.sandbox)
        state.tool_calls += 1
        self.log(state, "tool_call", {"tool": name, "args": args, "step_id": ctx.step_id})
        started = time.monotonic()
        try:
            observation = tool.run(args, ctx)
        except Exception as e:
            observation = Observation(
                uid("obs_"), name, "error", args, "Tool raised exception.", error=f"{type(e).__name__}: {e}"
            )
        observation.metrics["elapsed_seconds"] = time.monotonic() - started
        state.observations.append(observation)
        self.log(state, "observation", {"observation": observation.to_prompt_obj()})
        self.sandbox.write_json(
            f"tool_results/{state.tool_calls:03d}_{name}.json",
            {
                "call": {"tool": name, "args": args, "step_id": ctx.step_id},
                "observation": dataclasses.asdict(observation),
            },
        )
        return observation

    def write_report(self, state: TaskState, label: str, text: str) -> None:
        observation = self.call_tool(state, "create_report", {"text": text})
        if observation.status != "ok":
            raise RuntimeError(f"create_report failed: {observation.error or observation.digest}")
        path = observation.metrics.get("report_path")
        if path:
            state.reports.append(str(path))
        self.log(state, "report", {"label": label, "path": path})
        self.sandbox.write_text(f"reports/{label}.txt", text)

    def run(self, goal: str, *, task_id: Optional[str] = None) -> TaskState:
        state = TaskState(task_id=task_id or uid("task_"), goal=goal, status="running")
        self.log(state, "task_start", {"goal": goal, "limits": dict(self.limits)})

        try:
            # Stage 1: task analysis. The model only describes the request.
            analysis = self.run_prompt(
                state,
                "task_analysis",
                PROMPT_TASK_ANALYSIS,
                {"user_task": goal},
                output_format="markers",
            )
            state.stage_results["task_analysis"] = analysis
            self.sandbox.write_json("intermediate/analysis.json", analysis)

            # Stage 2: decomposition is an application decision for complex tasks.
            subtasks: List[Dict[str, Any]] = []
            if self.is_complex_task(goal, analysis):
                subtasks = self.run_prompt(
                    state,
                    "decomposition",
                    PROMPT_DECOMPOSITION,
                    {"analysis": analysis},
                    output_format="markers",
                )
                state.stage_results["decomposition"] = subtasks
                self.sandbox.write_json("intermediate/decomposition.json", subtasks)

            # Stage 3: plan exactly one assigned research operation.
            operation = self.run_prompt(
                state,
                "operation_plan",
                PROMPT_OPERATION_PLAN,
                {
                    "user_task": goal,
                    "analysis": analysis,
                    "subtasks": subtasks,
                    "operation_goal": (
                        "Collect reliable evidence on Alzheimer's disease, treatments, "
                        "controversies and misconceptions."
                    ),
                },
                output_format="markers",
            )
            state.stage_results["operation_plan"] = operation
            operation_goal = operation.get("operation_goal") or goal
            self.sandbox.write_json("intermediate/operation_plan.json", operation)

            # Stage 4: application chooses web_search, then a narrow query prompt.
            web_query = self.run_prompt(
                state,
                "search_query",
                PROMPT_SEARCH_QUERY,
                {"operation": operation, "research_question": operation_goal, "tool": "web_search"},
                output_format="single_string",
            )
            web_obs = self.call_tool(state, "web_search", {"query": web_query})
            web_interpretation = self.run_prompt(
                state,
                "interpret_tool_result",
                PROMPT_INTERPRET_TOOL_RESULT,
                {
                    "operation": operation,
                    "tool_name": "web_search",
                    "tool_args": {"query": web_query},
                    "tool_result": web_obs.to_prompt_obj(),
                },
                output_format="markers",
            )
            state.stage_results["web_search_interpretation"] = web_interpretation
            self.sandbox.write_json("intermediate/web_interpretation.json", web_interpretation)

            if web_obs.status in {"ok", "partial", "empty"}:
                web_facts = self.run_prompt(
                    state,
                    "extract_facts",
                    PROMPT_EXTRACT_FACTS,
                    {
                        "research_question": operation_goal,
                        "source": {
                            "name": "web_search",
                            "query": web_query,
                            "observation_id": web_obs.observation_id,
                        },
                        "material": web_obs.digest,
                    },
                    output_format="repeated_marker_blocks",
                )
                state.facts.extend(web_facts)

            # Stage 5: application independently chooses URL search.
            url_query = self.run_prompt(
                state,
                "search_query",
                PROMPT_SEARCH_QUERY,
                {
                    "operation": operation,
                    "research_question": operation_goal,
                    "tool": "url_search",
                    "target": "relevant source URLs",
                },
                output_format="single_string",
            )
            url_obs = self.call_tool(state, "url_search", {"query": url_query})
            url_interpretation = self.run_prompt(
                state,
                "interpret_tool_result",
                PROMPT_INTERPRET_TOOL_RESULT,
                {
                    "operation": operation,
                    "tool_name": "url_search",
                    "tool_args": {"query": url_query},
                    "tool_result": url_obs.to_prompt_obj(),
                },
                output_format="markers",
            )
            state.stage_results["url_search_interpretation"] = url_interpretation
            state.source_notes.append(
                {
                    "tool": "url_search",
                    "query": url_query,
                    "urls": url_obs.metrics.get("urls", []),
                    "interpretation": url_interpretation,
                }
            )
            self.sandbox.write_json("intermediate/url_interpretation.json", url_interpretation)

            # Stage 6: application chooses one candidate and asks only for its argument.
            candidates: List[str] = []
            for candidate in list(url_obs.metrics.get("urls", [])) + list(web_obs.metrics.get("urls", [])):
                candidate = str(candidate).strip()
                if candidate and candidate not in candidates:
                    candidates.append(candidate)
            candidates = candidates[: int(TOOL_CONFIG["url_search"]["max_results"])]

            if candidates:
                url_args = self.run_prompt(
                    state,
                    "tool_arguments",
                    PROMPT_TOOL_ARGUMENTS,
                    {
                        "tool_name": "fetch_url",
                        "tool_description": self.tools["fetch_url"].description,
                        "input_schema": self.tools["fetch_url"].input_schema,
                        "operation_goal": operation_goal,
                        "candidates": candidates,
                    },
                    output_format="compact_fields",
                )
                url = str(url_args.get("url") or "").strip()
                if url not in candidates:
                    raise PromptValidationError("fetch_url argument not grounded in tool metadata")
                page_obs = self.call_tool(state, "fetch_url", {"url": url})
                page_interpretation = self.run_prompt(
                    state,
                    "interpret_tool_result",
                    PROMPT_INTERPRET_TOOL_RESULT,
                    {
                        "operation": operation,
                        "tool_name": "fetch_url",
                        "tool_args": {"url": url},
                        "tool_result": page_obs.to_prompt_obj(),
                    },
                    output_format="markers",
                )
                state.stage_results["page_interpretation"] = page_interpretation
                self.sandbox.write_json("intermediate/page_interpretation.json", page_interpretation)

                if page_obs.status in {"ok", "partial", "empty"}:
                    page_facts = self.run_prompt(
                        state,
                        "extract_facts",
                        PROMPT_EXTRACT_FACTS,
                        {
                            "research_question": operation_goal,
                            "source": {
                                "name": "fetch_url",
                                "url": url,
                                "observation_id": page_obs.observation_id,
                            },
                            "material": page_obs.digest,
                        },
                        output_format="repeated_marker_blocks",
                    )
                    state.facts.extend(page_facts)

            self.sandbox.write_json("intermediate/facts.json", state.facts)

            # Stage 7: application-owned periodic report, not a model decision.
            if WRITE_PROGRESS_REPORT and TOOL_CONFIG["create_report"]["enabled"]:
                progress_lines = [
                    "PROGRESS REPORT",
                    f"Goal: {goal}",
                    "",
                    "Facts collected so far:",
                ]
                progress_lines.extend(
                    f"- {fact.get('claim', '')} [{fact.get('source', 'unknown source')}]"
                    for fact in state.facts
                )
                if len(progress_lines) == 4:
                    progress_lines.append("- No verified facts were extracted yet.")
                self.write_report(state, "progress_report", "\n".join(progress_lines))

            # Stage 8: compare, synthesize, verify, finalize.
            comparison = self.run_prompt(
                state,
                "compare_sources",
                PROMPT_COMPARE_SOURCES,
                {
                    "user_task": goal,
                    "facts": state.facts,
                    "source_notes": state.source_notes,
                    "observations": [o.to_prompt_obj() for o in state.observations],
                },
                output_format="markers",
            )
            state.stage_results["source_comparison"] = comparison
            self.sandbox.write_json("intermediate/source_comparison.json", comparison)

            synthesis = self.run_prompt(
                state,
                "synthesize",
                PROMPT_SYNTHESIZE,
                {
                    "user_task": goal,
                    "analysis": analysis,
                    "subtasks": subtasks,
                    "facts": state.facts,
                    "source_comparison": comparison,
                },
                output_format="text",
            )
            state.stage_results["synthesis"] = synthesis
            self.sandbox.write_text("intermediate/synthesis.txt", synthesis)

            verification = self.run_prompt(
                state,
                "verify",
                PROMPT_VERIFY,
                {
                    "user_task": goal,
                    "requirements": analysis.get("requirements", []),
                    "material": synthesis,
                    "facts": state.facts,
                },
                output_format="markers",
            )
            state.stage_results["verification"] = verification
            self.sandbox.write_json("intermediate/verification.json", verification)

            final_answer = self.run_prompt(
                state,
                "final_answer",
                PROMPT_FINAL_ANSWER,
                {
                    "user_task": goal,
                    "synthesis": synthesis,
                    "verification": verification,
                },
                output_format="text",
            )
            state.final_answer = final_answer
            self.sandbox.write_text("final_answer.txt", final_answer)

            if WRITE_FINAL_REPORT and TOOL_CONFIG["create_report"]["enabled"]:
                self.write_report(state, "final_report", final_answer)

            # Stage 9: the only system tool used by the stand.
            if TOOL_CONFIG["end_dialog"]["enabled"]:
                end_obs = self.call_tool(state, "end_dialog", {"text": final_answer})
                if end_obs.status != "ok":
                    raise RuntimeError(f"end_dialog failed: {end_obs.error or end_obs.digest}")

            state.status = "done"
            self.log(state, "task_done", {"final_answer": final_answer, "reports": state.reports})
        except Exception as e:
            state.status = "failed"
            state.error = f"{type(e).__name__}: {e}"
            self.log(state, "task_fail", {"error": state.error})

        return state

    def is_complex_task(self, goal: str, analysis: Dict[str, Any]) -> bool:
        text = f"{goal} {' '.join(analysis.get('requirements', []))}".lower()
        markers = ("meta-study", "compare", "multiple", "periodically", "complex", "сравн", "несколько")
        return any(marker in text for marker in markers)


# ============================
# Default tools used by the stand
# ============================


URL_RE = re.compile(r"https?://[^\s\)\]}>\"']+")


def extract_urls(text: str) -> List[str]:
    return sorted(set(URL_RE.findall(str(text or ""))))


def looks_empty(text: str) -> bool:
    lowered = str(text or "").lower()
    return not str(text or "").strip() or "nothing found" in lowered or "не удалось ничего найти" in lowered


class WebSearchTool:
    name = "web_search"
    description = "Default tool: search the web and return summarized sources."
    input_schema = {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}

    def run(self, args: Dict[str, Any], ctx: RunContext) -> Observation:
        query = str(args.get("query", "")).strip()
        if not query:
            return Observation(uid("obs_"), self.name, "error", args, "Empty query", error="empty query")
        if not TOOL_CONFIG["web_search"]["enabled"]:
            return Observation(uid("obs_"), self.name, "error", args, "Tool disabled", error="disabled")
        try:
            env = DefaultToolEnvironment(ctx.sandbox)
            raw = env.call(
                "default_tools.simple_web_search.simple_web_search",
                "main",
                query,
            )
            text = str(raw or "")
            urls = extract_urls(text)[: int(TOOL_CONFIG["web_search"]["max_results"])]
            status = "empty" if looks_empty(text) else "ok"
            return Observation(
                uid("obs_"),
                self.name,
                status,
                args,
                clip_text(text, int(LIMITS["max_raw_tool_chars"])),
                metrics={"urls": urls, "chars": len(text), "query": query},
                raw_text=text,
            )
        except Exception as e:
            return Observation(
                uid("obs_"), self.name, "error", args, "Web search failed", error=f"{type(e).__name__}: {e}"
            )


class URLSearchTool:
    name = "url_search"
    description = "Default tool: search for relevant URLs with titles and descriptions."
    input_schema = {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}

    def run(self, args: Dict[str, Any], ctx: RunContext) -> Observation:
        query = str(args.get("query", "")).strip()
        if not query:
            return Observation(uid("obs_"), self.name, "error", args, "Empty query", error="empty query")
        if not TOOL_CONFIG["url_search"]["enabled"]:
            return Observation(uid("obs_"), self.name, "error", args, "Tool disabled", error="disabled")
        try:
            env = DefaultToolEnvironment(ctx.sandbox)
            raw = env.call(
                "default_tools.get_web_links.get_web_links",
                "main",
                query,
            )
            text = str(raw or "")
            urls = extract_urls(text)[: int(TOOL_CONFIG["url_search"]["max_results"])]
            status = "empty" if looks_empty(text) or "search error" in text.lower() else "ok"
            return Observation(
                uid("obs_"),
                self.name,
                status,
                args,
                clip_text(text, int(LIMITS["max_raw_tool_chars"])),
                metrics={"urls": urls, "chars": len(text), "query": query},
                raw_text=text,
            )
        except Exception as e:
            return Observation(
                uid("obs_"), self.name, "error", args, "URL search failed", error=f"{type(e).__name__}: {e}"
            )


class FetchURLTool:
    name = "fetch_url"
    description = "Default tool: extract the main text from one web page."
    input_schema = {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}

    def run(self, args: Dict[str, Any], ctx: RunContext) -> Observation:
        url = str(args.get("url", "")).strip()
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            return Observation(uid("obs_"), self.name, "error", args, "Invalid URL", error="invalid URL")
        if not TOOL_CONFIG["fetch_url"]["enabled"]:
            return Observation(uid("obs_"), self.name, "error", args, "Tool disabled", error="disabled")
        try:
            env = DefaultToolEnvironment(ctx.sandbox)
            raw = env.call(
                "default_tools.get_web_page.get_web_page",
                "main",
                url,
            )
            text = clip_text(str(raw or ""), int(TOOL_CONFIG["fetch_url"]["max_chars"]))
            status = "empty" if looks_empty(text) else "ok"
            return Observation(
                uid("obs_"),
                self.name,
                status,
                args,
                text,
                metrics={"url": url, "chars": len(text)},
                raw_text=str(raw or ""),
            )
        except Exception as e:
            return Observation(
                uid("obs_"), self.name, "error", args, "Fetch failed", error=f"{type(e).__name__}: {e}"
            )


class CreateReportTool:
    name = "create_report"
    description = "Default system-like tool: save a report in the chat reports folder."
    input_schema = {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}

    def run(self, args: Dict[str, Any], ctx: RunContext) -> Observation:
        text = str(args.get("text", "")).strip()
        if not text:
            return Observation(uid("obs_"), self.name, "error", args, "Empty report", error="empty report")
        if not TOOL_CONFIG["create_report"]["enabled"]:
            return Observation(uid("obs_"), self.name, "error", args, "Tool disabled", error="disabled")
        try:
            env = DefaultToolEnvironment(ctx.sandbox)
            raw = str(env.call("default_tools.create_report.create_report", "main", text) or "")
            match = re.search(r"Report created:\s*(.+)", raw)
            report_path = str(ctx.sandbox.path / "reports" / match.group(1).strip()) if match else None
            ok = raw.startswith("Report saved") or raw.startswith("Report created:")
            return Observation(
                uid("obs_"),
                self.name,
                "ok" if ok else "error",
                args,
                raw,
                raw_ref=report_path,
                metrics={"chars": len(text), "report_path": report_path},
                raw_text=raw,
                error=None if ok else raw,
            )
        except Exception as e:
            return Observation(
                uid("obs_"), self.name, "error", args, "Report failed", error=f"{type(e).__name__}: {e}"
            )


class EndDialogTool:
    name = "end_dialog"
    description = "The only system tool: finish the dialogue with the final answer."
    input_schema = {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}

    def run(self, args: Dict[str, Any], ctx: RunContext) -> Observation:
        text = str(args.get("text", "")).strip()
        if not text:
            return Observation(uid("obs_"), self.name, "error", args, "Empty result", error="empty result")
        path = ctx.sandbox.write_text("end_dialog.txt", text)
        return Observation(
            uid("obs_"),
            self.name,
            "ok",
            args,
            "Dialogue ended",
            raw_ref=path,
            metrics={"chars": len(text)},
        )


# ============================
# Entry point
# ============================


def build_default_orchestrator(sandbox: ChatSandbox) -> Orchestrator:
    models = {name: OllamaChatAdapter(config) for name, config in MODEL_CONFIGS.items()}
    tools: List[Tool] = [
        WebSearchTool(),
        URLSearchTool(),
        FetchURLTool(),
        CreateReportTool(),
        EndDialogTool(),
    ]
    return Orchestrator(models=models, tools=tools, sandbox=sandbox)


def main() -> int:
    sandbox = ChatSandbox(CHATS_ROOT, CHAT_FOLDER_NAME)
    sandbox.reset()
    sandbox.write_json(
        "chat_info.json",
        {
            "task": TASK,
            "chat_folder": CHAT_FOLDER_NAME,
            "default_model": DEFAULT_MODEL,
            "model_for_prompt": MODEL_FOR_PROMPT,
            "model_params": MODEL_PARAMS,
            "tool_config": TOOL_CONFIG,
            "limits": LIMITS,
        },
    )

    orchestrator = build_default_orchestrator(sandbox)
    state = orchestrator.run(TASK)

    result = {
        "task_id": state.task_id,
        "status": state.status,
        "steps": state.step_count,
        "tool_calls": state.tool_calls,
        "retries": state.retries,
        "final_answer": state.final_answer,
        "error": state.error,
        "reports": state.reports,
        "chat_folder": str(sandbox.path),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if state.status == "done" else 1


if __name__ == "__main__":
    raise SystemExit(main())
