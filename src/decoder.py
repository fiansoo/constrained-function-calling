from dataclasses import dataclass
import json
from typing import Any, cast
import torch


@dataclass
class FunctionDef:
    name: str
    required_args: list[str]
    arg_types: dict[str, str]  # e.g. {"city": "string", "days": "integer"}
    arg_enums: dict[str, list[Any]] | None = (
        None  # e.g. {"unit": ["celsius", "fahrenheit"]}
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


def _is_valid_json_prefix(text: str) -> bool:
    """Checks basic JSON structural balance outside string literals."""
    stripped = text.lstrip()
    if not stripped:
        return True
    if not stripped.startswith("{"):
        return False

    in_string = False
    escape = False
    brace_depth = 0
    bracket_depth = 0

    for ch in stripped:
        if escape:
            escape = False
            continue
        if ch == "\\" and in_string:
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue

        if ch == "{":
            brace_depth += 1
        elif ch == "}":
            brace_depth -= 1
        elif ch == "[":
            bracket_depth += 1
        elif ch == "]":
            bracket_depth -= 1

        # Closed the outer object before the string ended, or went negative
        if brace_depth < 0 or bracket_depth < 0:
            return False

    return True


def _compatible_with_any_function(text: str, functions: list[FunctionDef]) -> bool:
    """Checks if `text` can still lead to a valid call for at least one FunctionDef."""
    stripped = text.strip()
    if not stripped:
        return True

    # 1. If the JSON object is complete, parse and validate name, required args, types, and enums
    if stripped.endswith("}") and stripped.count("{") == stripped.count("}"):
        try:
            payload = json.loads(stripped)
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

        # All required keys must exist
        if not all(req in args for req in fn.required_args):
            return False

        # No unknown argument keys
        if not set(args.keys()).issubset(set(fn.arg_types.keys())):
            return False

        # Validate each argument's type and optional enum value
        for key, val in args.items():
            expected_type = fn.arg_types.get(key)
            if expected_type is None or not _matches_expected_type(val, expected_type):
                return False
            if fn.arg_enums and key in fn.arg_enums and val not in fn.arg_enums[key]:
                return False

        return True

    # 2. While still building the prefix, check if any defined function name is still reachable
    valid_names = [fn.name for fn in functions]
    name_still_possible = any(
        (name in stripped) or (name.startswith(stripped.strip('{"name": ')))
        for name in valid_names
    )
    # Once `"name": "<fn_name>"` appears, require a known function name
    if '"name"' in stripped:
        return any(f'"{fn.name}"' in stripped for fn in functions)

    return name_still_possible or stripped.startswith("{")


def _build_token_pieces(model: Any, vocab_size: int) -> list[str]:
    """Decodes each single token ID once so the inner loop avoids repeated decode calls."""
    return [str(model.decode([tok_id])) for tok_id in range(vocab_size)]


def get_allowed_token_ids(
    current_text: str,
    functions: list[FunctionDef],
    vocab_size: int,
    model: Any,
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

    allowed_ids: list[int] = []
    for tok_id in range(vocab_size):
        candidate_text = current_text + pieces[tok_id]
        if _is_valid_json_prefix(candidate_text) and _compatible_with_any_function(
            candidate_text, functions
        ):
            allowed_ids.append(tok_id)

    result = allowed_ids if allowed_ids else list(range(vocab_size))
    if state_cache is not None:
        state_cache[current_text] = result
    return result


def decode_function_call(
    model: Any,
    prompt_ids: list[int],
    functions: list[FunctionDef],
    max_tokens: int = 256,
) -> str:
    generated_ids: list[int] = []
    current_text: str = ""
    vocab_size: int | None = None
    token_pieces: list[str] | None = None
    starter_ids: list[int] | None = None
    state_cache: dict[str, list[int]] = {}

    for _ in range(max_tokens):
        logits = model.get_logits_from_input_ids(prompt_ids + generated_ids)
        if vocab_size is None:
            vocab_size = int(logits.shape[-1])
            token_pieces = _build_token_pieces(model, vocab_size)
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
