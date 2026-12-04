import argparse
from pathlib import Path
import json
from src.schemas import FunctionCal, FunctionDef
from llm_sdk import Small_LLM_Model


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
    functions_path = Path(args.functions_definition)
    input_path = Path(args.input)
    output_path = Path(args.output)

    args = parse_args()
    raw_functions = json.loads(functions_path.read_text(encoding="utf-8"))
    raw_tests = json.loads(input_path.read_text(encoding="utf-8"))

    functions: list[FunctionDef] = [
        FunctionDef.model_validate(item) for item in raw_functions
    ]
    tests: list[FunctionCal] = [FunctionCal.model_validate(item) for item in raw_tests]
    model = Small_LLM_Model()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Loaded {len(functions)} functions and {len(tests)} tests")
    results: list[dict[str, object]] = [
        {"prompt": test.prompt, "function": None, "arguments": {}} for test in tests
    ]
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
