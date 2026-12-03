"""CLI entry point for `python -m src`."""

import sys

from .application.runner import Application
from .infrastructure.config import Config


def main(argv: list[str] | None = None) -> int:
    """Run the CallMeMayBe CLI application.

    Args:
        argv: Optional list of CLI arguments.

    Returns:
        Exit status code (0 on success, 1 on failure).
    """
    try:
        from time import perf_counter
        from datetime import datetime

        times = datetime.now()
        start = perf_counter()
        config = Config.load_from_arg(argv)
        app = Application(config=config)
        # app.run()
        results = app.run()
        print(f"\nSuccessfully processed {len(results)} prompt(s).")
        print(f"Results saved to: {config.output}")

        # for index, result in enumerate(results, start=1):
        #     print(f"\n--- Result  {index} in {datetime.now()} ---")
        #     print(result.model_dump_json(indent=2))

        from datetime import datetime
        from rich.console import Console
        from rich.panel import Panel
        from rich.syntax import Syntax

        console = Console()

        for index, result in enumerate(results, start=1):
            timestamp = datetime.now().strftime("%H:%M:%S")

            json_output = Syntax(
                result.model_dump_json(indent=4),
                "json",
                theme="monokai",
                line_numbers=False,
            )

            console.print(
                Panel(
                    json_output,
                    title=f"[bold cyan]Result #{index}[/bold cyan]",
                    subtitle=f"[dim]{timestamp}[/dim]",
                    border_style="cyan",
                    expand=False,
                )
            )

        decoding_time = perf_counter() - start
        print(f"Decoding Time = {decoding_time} :: {times} - {datetime.now()}")
        return 0
        # return 0
    except (FileNotFoundError, ValueError, OSError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Unexpected error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
