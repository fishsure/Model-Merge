"""Shared, text-only ScienceWorld interaction contract (no veRL dependency)."""

from __future__ import annotations

import copy
import re
from typing import Any

HARNESS_VERSION = "grammar-state-v2-line-stop"
CANONICAL_EVAL_HARNESS_VERSION = "grammar-state-v2-canonical-prefix-eval-v1"


def close_action_turn(token_ids, response_mask, response_logprobs, end_id):
    """Line-stop responses need a synthetic ChatML end, never a policy target."""
    if token_ids and token_ids[-1] == end_id:
        return token_ids, response_mask, response_logprobs
    return (
        token_ids + [end_id],
        response_mask + [0],
        response_logprobs + [0.0] if response_logprobs is not None else None,
    )


def action_tokenizer(tokenizer):
    """Qwen action-only template: omit the synthetic empty thinking prefix.

    Qwen removes historical thinking blocks when re-rendering later user turns.
    Not inserting them in the first place keeps incremental action trajectories
    identical to full-history rendering. Do not alter the shared tokenizer.
    """
    result = copy.copy(tokenizer)
    template = result.chat_template
    marker = "{{- '<think>\\n\\n</think>\\n\\n' }}"
    if not isinstance(template, str) or marker not in template:
        raise ValueError(
            "ScienceWorld action template currently requires the verified Qwen3.5 chat template"
        )
    result.chat_template = template.replace(marker, "{{- '' }}")
    return result


def canonical_action_tokenizer(tokenizer):
    """Eval-only nonthinking prefix, kept identically in every historical turn.

    Native Qwen rendering drops old empty thinking blocks after a new user turn.
    Keep those blocks so append-only tokens equal the full-history template;
    otherwise restoring the native initial prefix alone corrupts later turns.
    """
    result = copy.copy(tokenizer)
    template = result.chat_template
    marker = "{{- '<think>\\n\\n</think>\\n\\n' }}"
    condition = "{%- if loop.index0 > ns.last_query_index %}"
    if (
        not isinstance(template, str)
        or marker not in template
        or template.count(condition) != 1
    ):
        raise ValueError("Canonical eval requires the verified Qwen3.5 chat template")
    result.chat_template = template.replace(condition, "{%- if true %}")
    return result


SYSTEM_PROMPT = (
    "You are an agent in ScienceWorld. Complete the task efficiently. "
    "Output exactly one concrete simulator action on one line, with no explanation, "
    "JSON, Markdown, or thinking. Use the simulator action syntax shown in each state. "
    "Replace OBJ placeholders with concrete object names from the observation or inventory. "
    "Never output placeholders such as OBJ. "
    "Use the current observation, inventory, and interaction history. "
    "Action syntax describes command forms, not a guarantee that an action is currently possible. "
    "The simulator returns feedback when an object or action is unavailable. "
    "An action may be necessary even when it does not immediately increase the score. "
    "Do not repeat an action that failed without a relevant state change."
)


def refresh_state(env, observation: str, info: dict[str, Any]) -> dict[str, Any]:
    """Fill missing API fields, without consulting gold paths or future states."""
    state = dict(info)
    if not state.get("taskDesc"):
        state["taskDesc"] = env.get_task_description()
    if "look" not in state:
        state["look"] = env.look()
    if "inv" not in state:
        state["inv"] = env.inventory()
    # Only short upstream grammar templates; NEVER expand action-object products.
    state["action_templates"] = list(
        dict.fromkeys(str(x) for x in env.get_possible_actions())
    )
    if hasattr(env, "get_possible_objects"):
        state["visible_objects"] = list(
            dict.fromkeys(str(x) for x in env.get_possible_objects())
        )
    else:
        state[
            "visible_objects"
        ] = []  # The observation/inventory still supply referents.
    return state


def next_state_prompt(
    observation: str,
    info: dict[str, Any],
    *,
    previous_action: str = "",
    score_delta: int | float = 0,
    recent_actions: list[str] | None = None,
) -> str:
    if "action_templates" not in info or "look" not in info:
        raise ValueError(
            "ScienceWorld prompt requires refreshed look and action_templates fields"
        )
    templates = "\n".join(info["action_templates"])
    objects = (
        "; ".join(info.get("visible_objects", [])) or "See observation and inventory."
    )
    recent = " -> ".join((recent_actions or [])[-4:]) or "none"
    return (
        f"Task: {info.get('taskDesc', '')}\n"
        f"Previous action: {previous_action or 'none'}\n"
        f"Result: {observation}\n"
        f"Current observation: {info['look']}\n"
        f"Inventory: {info.get('inv', '')}\n"
        f"Current score: {info.get('score', 0)} (change: {score_delta:+g})\n"
        f"Recent actions: {recent}\n"
        f"Observable object names (not action combinations): {objects}\n"
        f"Action syntax (replace OBJ placeholders; do not output templates):\n{templates}\n"
        "Output one concrete action using the syntax above. Ground object names in "
        "the observation or inventory and use the simulator feedback to correct mistakes."
    )


def initial_state_prompt(env, observation: str, info: dict[str, Any]) -> str:
    return next_state_prompt(observation, refresh_state(env, observation, info))


def parse_action(text: str) -> str:
    """Reject malformed responses rather than silently inventing a look action."""
    value = text.strip()
    if "</think>" in value:
        value = value.rsplit("</think>", 1)[-1].strip()
    if not value or "\n" in value or "\r" in value or "<think>" in value:
        raise ValueError("Output exactly one action on one line, with no explanation")
    if re.search(r"\bOBJ\w*\b", value) or value.startswith(("{", "[", "```")):
        raise ValueError("Output a concrete simulator action, not JSON or a template")
    return value


def checked_action(text: str, info: dict[str, Any]) -> str:
    # The simulator is authoritative about applicability and aliases. A candidate
    # list is neither needed in the model context nor used as an exact-match gate.
    return parse_action(text)
