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
        config = Config.load_from_arg(argv)
        app = Application(config=config)
        app.run()
        return 0
    except (FileNotFoundError, ValueError, OSError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Unexpected error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
