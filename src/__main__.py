"""CLI entry point for `python -m src`."""

from datetime import datetime
import sys

from .application.runner import Application
from .infrastructure.config import Config
from .model.model import FunctionCallResult


def consolelog(index: int, result: FunctionCallResult) -> None:
    """Print a formatted function call result to stdout."""
    timestamp = datetime.now().strftime("%H:%M:%S")
    json_output = result.model_dump_json(indent=4)
    header = f"--- Result #{index} [{timestamp}] ---"
    print(header)
    print(json_output)
    print("-" * len(header))


def main(argv: list[str] | None = None) -> int:
    """Run the CallMeMayBe CLI application.

    Args:
        argv: Optional list of CLI arguments.

    Returns:
        Exit status code (0 on success, 1 on failure).
    """
    try:
        from time import perf_counter

        times = datetime.now()
        start = perf_counter()
        config = Config.load_from_arg(argv)
        app = Application(config=config)
        results = app.run()
        print(f"\nSuccessfully processed {len(results)} prompt(s).")
        print(f"Results saved to: {config.output}")

        for index, result in enumerate(results, start=1):
            consolelog(index=index, result=result)

        decoding_time = perf_counter() - start
        print(f"Decoding Time = {decoding_time} :: {times} - {datetime.now()}")
        return 0

    except KeyboardInterrupt:
        print("\nProgram terminated by user.")
        return 1
    except (FileNotFoundError, ValueError, OSError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Unexpected error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
