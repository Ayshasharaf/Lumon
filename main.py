import sys

from config.settings import settings


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "web"

    if mode == "web":
        import uvicorn

        print("Starting Lumon…")
        print(f"Open http://{settings.host}:{settings.port} in your browser")
        uvicorn.run(
            "lumon.api.app:app",
            host=settings.host,
            port=settings.port,
            reload=False,
        )
    else:
        print("Usage:")
        print("  python main.py web   ← start web UI")


if __name__ == "__main__":
    main()
