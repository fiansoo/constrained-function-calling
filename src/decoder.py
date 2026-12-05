import json
import time
from typing import Any, cast

import torch
from llm_sdk import Small_LLM_Model

from src.schemas import FunctionDef


def build_prompt(user_prompt: str, functions: list[FunctionDef]) -> str:
    funcs_desc = json.dumps(
        [fn.model_dump() for fn in functions],
        indent=2,
    )
    return (
        "You are a function-calling assistant. "
        "Select the best function and extract its arguments as a valid JSON object "
        'with keys "name" and "arguments".\n\n'
        f"Available functions:\n{funcs_desc}\n\n"
        f"User request: {user_prompt}\n"
        "JSON response:\n"
    )


def apply_mask(logits: torch.Tensor, allowed_ids: list[int]) -> torch.Tensor:
    masked = torch.full_like(logits, float("-inf"))
    if allowed_ids:
        idx = torch.tensor(allowed_ids, device=logits.device, dtype=torch.long)
        masked[idx] = logits[idx]
    return masked


def _matches_expected_type(value: Any, expected_type: str) -> bool:
    checks: dict[str, bool] = {
        "string": isinstance(value, str),
        "integer": isinstance(value, int) and not isinstance(value, bool),
        "number": isinstance(value, (int, float)) and not isinstance(value, bool),
        "boolean": isinstance(value, bool),
        "array": isinstance(value, list),
        "object": isinstance(value, dict),
    }
    return checks.get(expected_type, False)


def _scan_json_state(
    text: str,
    in_string: bool = False,
    escape: bool = False,
    brace_depth: int = 0,
    bracket_depth: int = 0,
    seen_root_open: bool = False,
) -> tuple[bool, bool, int, int, bool, bool]:
    """Incrementally scans `text` and returns (in_string, escape, brace_depth, bracket_depth, seen_root_open, is_valid)."""
    for ch in text:
        if escape:
            escape = False
            continue
        if ch == "\\" and in_string:
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string or ch.isspace():
            continue

        if not seen_root_open:
            if ch == "{":
                seen_root_open = True
                brace_depth = 1
            else:
                return (
                    in_string,
                    escape,
                    brace_depth,
                    bracket_depth,
                    seen_root_open,
                    False,
                )
            continue

        if ch == "{":
            brace_depth += 1
        elif ch == "}":
            brace_depth -= 1
        elif ch == "[":
            bracket_depth += 1
        elif ch == "]":
            bracket_depth -= 1

        if brace_depth < 0 or bracket_depth < 0:
            return in_string, escape, brace_depth, bracket_depth, seen_root_open, False

        if brace_depth == 0 and bracket_depth == 0 and ch != "}":
            return in_string, escape, brace_depth, bracket_depth, seen_root_open, False

    return in_string, escape, brace_depth, bracket_depth, seen_root_open, True


def _is_complete_json_object(text: str) -> bool:
    stripped = text.strip()
    if not stripped.endswith("}"):
        return False
    _, _, brace_depth, bracket_depth, seen_root_open, is_valid = _scan_json_state(
        stripped
    )
    return is_valid and seen_root_open and brace_depth == 0 and bracket_depth == 0


def _extract_schema_constraints(
    fn: FunctionDef,
) -> tuple[list[str], dict[str, str], dict[str, list[Any]]]:
    """Reads required args, arg types, and optional enum values from FunctionDef."""
    schema_data = fn.model_dump()
    params = schema_data.get("parameters") if isinstance(schema_data, dict) else None
    if not isinstance(params, dict):
        params = {}

    raw_required = params.get("required", [])
    required_args = (
        [str(item) for item in raw_required] if isinstance(raw_required, list) else []
    )

    raw_props = params.get("properties", {})
    arg_types: dict[str, str] = {}
    arg_enums: dict[str, list[Any]] = {}

    if isinstance(raw_props, dict):
        for prop_name, prop_spec in raw_props.items():
            if not isinstance(prop_spec, dict):
                continue
            prop_type = prop_spec.get("type")
            if isinstance(prop_type, str):
                arg_types[str(prop_name)] = prop_type
            enum_vals = prop_spec.get("enum")
            if isinstance(enum_vals, list):
                arg_enums[str(prop_name)] = enum_vals

    return required_args, arg_types, arg_enums


def _is_valid_complete_call(text: str, functions: list[FunctionDef]) -> bool:
    """Validates a complete JSON object against `functions` schemas."""
    try:
        payload = json.loads(text.strip())
    except json.JSONDecodeError:
        return False

    if not isinstance(payload, dict):
        return False

    fn_name = payload.get("name")
    args = payload.get("arguments")
    if not isinstance(fn_name, str) or not isinstance(args, dict):
        return False

    fn = next((f for f in functions if f.name == fn_name), None)
    if fn is None:
        return False

    required_args, arg_types, arg_enums = _extract_schema_constraints(fn)

    if not all(req in args for req in required_args):
        return False

    if arg_types and not set(args.keys()).issubset(set(arg_types.keys())):
        return False

    for key, val in args.items():
        expected_type = arg_types.get(key)
        if expected_type is None or not _matches_expected_type(val, expected_type):
            return False
        if key in arg_enums and val not in arg_enums[key]:
            return False

    return True


def _build_token_pieces(model: Small_LLM_Model, vocab_size: int) -> list[str]:
    """Decodes each single token ID once so the inner loop avoids repeated decode calls."""
    return [str(model.decode([tok_id])) for tok_id in range(vocab_size)]


def get_allowed_token_ids(
    current_text: str,
    functions: list[FunctionDef],
    vocab_size: int,
    model: Small_LLM_Model,
    generated_ids: list[int] | None = None,
    token_pieces: list[str] | None = None,
    starter_ids: list[int] | None = None,
    state_cache: dict[str, list[int]] | None = None,
) -> list[int]:
    pieces = (
        token_pieces
        if token_pieces is not None
        else _build_token_pieces(model, vocab_size)
    )

    if current_text == "":
        if starter_ids is not None:
            return starter_ids if starter_ids else list(range(vocab_size))
        computed_starters = [
            tok_id
            for tok_id in range(vocab_size)
            if pieces[tok_id].lstrip().startswith("{")
        ]
        return computed_starters if computed_starters else list(range(vocab_size))

    if state_cache is not None and current_text in state_cache:
        return state_cache[current_text]

    _ = generated_ids
    in_str, esc, brace_d, bracket_d, seen_open, is_valid = _scan_json_state(
        current_text
    )
    if not is_valid:
        fallback = list(range(vocab_size))
        if state_cache is not None:
            state_cache[current_text] = fallback
        return fallback

    root_closed = seen_open and not in_str and brace_d == 0 and bracket_d == 0
    allowed_ids: list[int] = []

    for tok_id in range(vocab_size):
        piece = pieces[tok_id]
        if not piece:
            continue

        # Once the root JSON object is closed, only whitespace is allowed
        if root_closed:
            if piece.isspace():
                allowed_ids.append(tok_id)
            continue

        _, _, next_brace, next_bracket, next_seen_open, piece_ok = _scan_json_state(
            piece,
            in_string=in_str,
            escape=esc,
            brace_depth=brace_d,
            bracket_depth=bracket_d,
            seen_root_open=seen_open,
        )
        if not piece_ok:
            continue

        if next_seen_open and next_brace == 0 and next_bracket == 0:
            if not _is_valid_complete_call(current_text + piece, functions):
                continue

        allowed_ids.append(tok_id)

    result = allowed_ids if allowed_ids else list(range(vocab_size))
    if state_cache is not None:
        state_cache[current_text] = result
    return result


def decode_function_call(
    model: Small_LLM_Model,
    prompt_ids: list[int],
    functions: list[FunctionDef],
    max_tokens: int = 256,
    token_pieces: list[str] | None = None,
    starter_ids: list[int] | None = None,
) -> str:
    generated_ids: list[int] = []
    current_text: str = ""
    vocab_size: int | None = len(token_pieces) if token_pieces is not None else None
    state_cache: dict[str, list[int]] = {}
    start_time = time.perf_counter()

    for step in range(max_tokens):
        if step > 0 and step % 20 == 0:
            elapsed = time.perf_counter() - start_time
            print(f"    ...step {step}/{max_tokens} ({elapsed:.1f}s)", flush=True)

        raw_logits = model.get_logits_from_input_ids(prompt_ids + generated_ids)
        logits = torch.as_tensor(raw_logits, dtype=torch.float32)
        if vocab_size is None:
            vocab_size = int(logits.shape[-1])
        if token_pieces is None:
            token_pieces = _build_token_pieces(model, vocab_size)
        if starter_ids is None:
            starter_ids = [
                tok_id
                for tok_id in range(vocab_size)
                if token_pieces[tok_id].lstrip().startswith("{")
            ]

        allowed_ids = get_allowed_token_ids(
            current_text=current_text,
            functions=functions,
            vocab_size=vocab_size,
            model=model,
            generated_ids=generated_ids,
            token_pieces=token_pieces,
            starter_ids=starter_ids,
            state_cache=state_cache,
        )
        masked_logits = apply_mask(logits, allowed_ids)
        next_id = int(torch.argmax(masked_logits).item())
        generated_ids.append(next_id)
        current_text = str(model.decode(generated_ids))

        if _is_complete_json_object(current_text):
            break

    return cast(str, model.decode(generated_ids))
