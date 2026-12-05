"""Pydantic data models for prompts, function definitions, and results."""

from typing import Any, Literal

try:
    from pydantic import BaseModel, ConfigDict, Field
except ImportError as exc:
    raise RuntimeError(
        "Missing dependency: pydantic. Install it using 'uv sync'."
    ) from exc


ParameterType = Literal[
    "string",
    "number",
    "boolean",
    "integer",
    "array",
    "object",
]


class PromptItem(BaseModel):
    """Represent a single natural-language user prompt."""

    model_config = ConfigDict(extra="forbid")

    prompt: str


class ParameterDefinition(BaseModel):
    """Represent a function parameter schema definition."""

    model_config = ConfigDict(extra="ignore")

    type: ParameterType
    description: str = ""


class ReturnDefinition(BaseModel):
    """Represent a function return type definition."""

    model_config = ConfigDict(extra="ignore")

    type: ParameterType


class FunctionDefinition(BaseModel):
    """Represent a callable function definition."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    description: str = ""
    parameters: dict[str, ParameterDefinition] = Field(default_factory=dict)
    returns: ReturnDefinition | None = None


class FunctionCallResult(BaseModel):
    """Represent the validated output for a single function call."""

    model_config = ConfigDict(extra="forbid")

    prompt: str
    name: str = Field(min_length=1)
    parameters: dict[str, Any] = Field(default_factory=dict)
