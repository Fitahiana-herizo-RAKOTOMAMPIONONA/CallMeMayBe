
from ..infrastructure.config import Config
from ..infrastructure.input_loader import (
    load_function_definitions,
    load_prompts,
)


class Application:
    def __init__(self, config: Config) -> None:
        self.config = config

    def run(self) -> None:
        functions = load_function_definitions(
            self.config.functions_definition
        )

        prompts = load_prompts(self.config.input)

        self.display_results(functions, prompts)

    @staticmethod
    def display_results(functions, prompts) -> None:
        print("\n===== PROMPTS =====")

        for prompt in prompts:
            print(prompt)

        print("\n===== FUNCTIONS =====")

        for function in functions:
            print(function)
