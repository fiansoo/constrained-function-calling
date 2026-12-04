import json
from llm_sdk import Small_LLM_Model
from src.schemas import FunctionDef
from typing import cast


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


def decode_function_call(
    model: Small_LLM_Model,
    prompt_ids: list[int],
    functions: list[FunctionDef],
    max_tokens: int = 256,
) -> str:
    generated_ids: list[int] = []
    for _ in range(max_tokens):
        logits = model.get_logits_from_input_ids(prompt_ids + generated_ids)
        next_id = max(range(len(logits)), key=lambda i: logits[i])
        generated_ids.append(next_id)
        current_text = model.decode(generated_ids)
        if current_text.strip().endswith("}") and current_text.count(
            "{"
        ) == current_text.count("}"):
            break
    return cast(str, model.decode(generated_ids))
