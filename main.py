"""Legacy root launcher delegating to `src.__main__`."""

from src.__main__ import main


if __name__ == "__main__":
    raise SystemExit(main())
