"""CLI entry point for `python -m src`."""

from __future__ import annotations

from datetime import datetime
from time import perf_counter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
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
        Exit status code (0 on success, 1 on failure, 130 on interrupt).
    """
    try:
        from .application.runner import Application
        from .infrastructure.config import Config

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
        print("[ERROR] Execution interrupted by user (KeyboardInterrupt).")
        return 130
    except (
        FileNotFoundError,
        ValueError,
        OSError,
        RuntimeError,
        ImportError,
    ) as exc:
        print(f"[ERROR] {exc}")
        return 1
    except Exception as exc:
        print(f"[ERROR] Unexpected error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
