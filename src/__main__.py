import argparse
import json
from pathlib import Path

import torch
from llm_sdk import Small_LLM_Model

from src.decoder import build_prompt, decode_function_call
from src.schemas import FunctionCal, FunctionDef


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Constrained function calling CLI")
    parser.add_argument(
        "--functions_definition",
        type=Path,
        default=Path("data/input/functions_definition.json"),
        help="Path to function definitions JSON file",
    )
    parser.add_argument("--input", default="data/input/function_calling_tests.json")
    parser.add_argument("--output", default="data/output/function_calls.json")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    functions_path = Path(args.functions_definition)
    input_path = Path(args.input)
    output_path = Path(args.output)

    raw_functions = json.loads(functions_path.read_text(encoding="utf-8"))
    raw_tests = json.loads(input_path.read_text(encoding="utf-8"))

    functions: list[FunctionDef] = [
        FunctionDef.model_validate(item) for item in raw_functions
    ]
    tests: list[FunctionCal] = [FunctionCal.model_validate(item) for item in raw_tests]
    model = Small_LLM_Model()
    token_pieces: list[str] | None = None
    starter_ids: list[int] | None = None
    results: list[str] = []

    for idx, test in enumerate(tests, start=1):
        print(f"[{idx}/{len(tests)}] Running test...", flush=True)
        prompt_text = build_prompt(test.prompt, functions)
        prompt_ids: list[int] = [int(x) for x in model.encode(prompt_text).tolist()[0]]
        raw_json = decode_function_call(
            model=model,
            prompt_ids=prompt_ids,
            functions=functions,
            token_pieces=token_pieces,
            starter_ids=starter_ids,
        )
        if token_pieces is None:
            vocab_size = int(
                torch.as_tensor(model.get_logits_from_input_ids(prompt_ids)).shape[-1]
            )
            token_pieces = [str(model.decode([tok_id])) for tok_id in range(vocab_size)]
            starter_ids = [
                tok_id
                for tok_id in range(vocab_size)
                if token_pieces[tok_id].lstrip().startswith("{")
            ]
        results.append(raw_json)
        print(raw_json, flush=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
