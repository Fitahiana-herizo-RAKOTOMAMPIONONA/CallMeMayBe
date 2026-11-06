from pydantic import BaseModel, ConfigDict, Field


class PromptItem(BaseModel):
    """Represent a user prompt."""

    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(min_length=1)


class ParameterDefinition(BaseModel):
    """Represent a function parameter definition."""

    model_config = ConfigDict(extra="forbid")

    type: str


class ReturnDefinition(BaseModel):
    """Represent a function return type."""

    model_config = ConfigDict(extra="forbid")

    type: str


class FunctionDefinition(BaseModel):
    """Represent a callable function definition."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    description: str
    parameters: dict[str, ParameterDefinition]
    returns: ReturnDefinition
