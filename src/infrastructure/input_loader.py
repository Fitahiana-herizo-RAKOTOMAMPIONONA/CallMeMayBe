
import json

from pathlib import Path
from typing import Any
from pydantic import ValidationError
from ..model.model import FunctionDefinition, PromptItem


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
    """Load and validate the prompt list."""
    data = load_json(path)

    if not isinstance(data, list):
        raise ValueError(
            f"Expected a JSON array in '{path}'."
        )

    try:
        return [
            PromptItem.model_validate(item)
            for item in data
        ]
    except ValidationError as error:
        raise ValueError(
            f"Invalid prompt data in '{path}': {error}"
        ) from error


def load_function_definitions(
    path: Path,
) -> list[FunctionDefinition]:
    """Load and validate function definitions."""
    data = load_json(path)

    if not isinstance(data, list):
        raise ValueError(
            f"Expected a JSON array in '{path}'."
        )

    try:
        definitions = [
            FunctionDefinition.model_validate(item)
            for item in data
        ]
    except ValidationError as error:
        raise ValueError(
            f"Invalid function definitions in '{path}': {error}"
        ) from error

    names = [function.name for function in definitions]

    if len(names) != len(set(names)):
        raise ValueError(
            "Function definitions contain duplicate names."
        )

    return definitions
