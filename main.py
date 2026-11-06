from src.infrastructure.config import Config
from src.application.runner import Application


def main() -> int:
    try:
        config = Config()
        config.load_from_arg()

        app = Application(config)
        app.run()

        return 0

    except Exception as exc:
        print(f"Erreur lors de l'exécution : {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
