"""JSON input loading and output persistence utilities."""

import json
from pathlib import Path
from typing import Any

try:
    from pydantic import ValidationError
except ImportError as exc:
    raise RuntimeError(
        "Missing dependency: pydantic. Install it using 'uv sync'."
    ) from exc

from ..model.model import (
    FunctionCallResult,
    FunctionDefinition,
    PromptItem,
)


def load_json(path: Path) -> Any:
    """Load JSON data from a file.

    Args:
        path: Path to the JSON file.

    Returns:
        The decoded JSON data.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the JSON content is invalid.
        OSError: If the file cannot be read.
    """
    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid JSON in '{path}': {error}"
        ) from error


def load_prompts(path: Path) -> list[PromptItem]:
    """Load and validate the input prompt list.

    Args:
        path: Path to the prompts JSON file.

    Returns:
        List of validated PromptItem objects.

    Raises:
        ValueError: If the JSON is not an array or fails validation.
    """
    data = load_json(path)

    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON array in '{path}'.")

    try:
        return [PromptItem.model_validate(item) for item in data]
    except ValidationError as error:
        raise ValueError(
            f"Invalid prompt data in '{path}': {error}"
        ) from error


def load_function_definitions(path: Path) -> list[FunctionDefinition]:
    """Load and validate callable function definitions.

    Args:
        path: Path to the function definitions JSON file.

    Returns:
        List of validated FunctionDefinition objects.

    Raises:
        ValueError: If the JSON is invalid, empty, or has duplicate names.
    """
    data = load_json(path)

    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON array in '{path}'.")

    try:
        definitions = [
            FunctionDefinition.model_validate(item) for item in data
        ]
    except ValidationError as error:
        raise ValueError(
            f"Invalid function definitions in '{path}': {error}"
        ) from error

    if not definitions:
        raise ValueError(
            f"No function definitions found in '{path}'."
        )

    names = [function.name for function in definitions]
    if len(names) != len(set(names)):
        raise ValueError("Function definitions contain duplicate names.")

    return definitions


def save_results(path: Path, results: list[FunctionCallResult]) -> None:
    """Write validated function call results to a JSON file.

    Args:
        path: Destination JSON file path.
        results: List of FunctionCallResult items to serialize.

    Raises:
        OSError: If the file cannot be written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [item.model_dump() for item in results]
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)
        file.write("\n")
