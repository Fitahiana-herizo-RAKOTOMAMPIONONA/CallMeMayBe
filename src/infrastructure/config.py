
import argparse
from pathlib import Path

from pydantic import BaseModel, ConfigDict


class Config(BaseModel):
    """Store and validate the application configuration."""

    model_config = ConfigDict(extra="forbid")

    input: Path = Path("data/input/function_calling_tests.json")
    output: Path = Path("data/output/function_calling_results.json")
    functions_definition: Path = Path(
        "data/input/functions_definition.json"
    )

    @classmethod
    def load_from_arg(cls, argv: list[str] | None = None) -> "Config":
        """Parse command-line arguments and build the configuration."""
        parser = argparse.ArgumentParser(
            description="Generate function calls using an LLM."
        )

        parser.add_argument(
            "--input",
            type=Path,
            default=Path("data/input/function_calling_tests.json"),
            help="Path to the input JSON file.",
        )
        parser.add_argument(
            "--output",
            type=Path,
            default=Path("data/output/function_calling_results.json"),
            help="Path to the output JSON file.",
        )
        parser.add_argument(
            "--functions_definition",
            type=Path,
            default=Path("data/input/functions_definition.json"),
            help="Path to the function definitions JSON file.",
        )

        args = parser.parse_args(argv)
        return cls(**vars(args))

    def validate(self) -> None:
        """Validate the required input files."""
        for path in (self.input, self.functions_definition):
            if not path.is_file():
                raise FileNotFoundError(
                    f"Required file not found: {path}"
                )

    def prepare_output(self) -> None:
        """Create the output directory when necessary."""
        self.output.parent.mkdir(parents=True, exist_ok=True)
