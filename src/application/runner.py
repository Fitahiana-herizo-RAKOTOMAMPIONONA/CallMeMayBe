"""Application orchestration for LLM function calling."""

from pathlib import Path

from pydantic import BaseModel, ConfigDict

from ..decoder.constrained_decoder import ConstrainedDecoder
from ..infrastructure.config import Config
from ..infrastructure.input_loader import (
    load_function_definitions,
    load_prompts,
    save_results,
)
from ..infrastructure.vocabulary import Vocabulary
from ..model.model import FunctionCallResult


class Application(BaseModel):
    """Coordinate loading inputs, constrained decoding, and saving output."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    config: Config

    def run(self) -> list[FunctionCallResult]:
        """Execute the end-to-end function calling pipeline.

        Returns:
            List of validated FunctionCallResult items written to disk.
        """
        self.config.validate_paths()
        self.config.prepare_output()

        functions = load_function_definitions(
            self.config.functions_definition
        )
        prompts = load_prompts(self.config.input)

        if not prompts:
            save_results(self.config.output, [])
            return []

        from llm_sdk import Small_LLM_Model

        model = Small_LLM_Model()
        vocab = Vocabulary.from_vocab_file(
            Path(model.get_path_to_vocab_file())
        )
        decoder = ConstrainedDecoder(model=model, vocab=vocab)

        results: list[FunctionCallResult] = []
        for item in prompts:
            result = decoder.decode_prompt(item.prompt, functions)
            results.append(result)

        save_results(self.config.output, results)
        return results
