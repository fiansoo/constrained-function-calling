import argparse
from pathlib import Path
import json
from src.schemas import FunctionCal, FunctionDef
from llm_sdk import Small_LLM_Model
from src.decoder import build_prompt, decode_function_call


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Constrained function calling CLI")
    _ = parser.add_argument(
        "--functions_definition",
        type=Path,
        default=Path("data/input/functions_definition.json"),
        help="Path to function definitions JSON file",
    )
    _ = parser.add_argument("--input", default="data/input/function_calling_tests.json")
    _ = parser.add_argument("--output", default="data/output/function_calls.json")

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
    results: list[str] = []
    for test in tests:
        prompt_text = build_prompt(test.prompt, functions)
        prompt_ids: list[int] = [int(x) for x in model.encode(prompt_text).tolist()[0]]
        raw_json = decode_function_call(
            model=model,
            prompt_ids=prompt_ids,
            functions=functions,
        )
        results.append(raw_json)
        print(raw_json)


if __name__ == "__main__":
    main()
