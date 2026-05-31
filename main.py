import sys


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "web"



    if mode == "web":
        import uvicorn
        print("Starting LocalLens Web UI...")
        print("Open http://localhost:8000 in your browser")
        uvicorn.run(
            "lumon.api.app:app",
            host="0.0.0.0",
            port=8000,
            reload=False
        )

    else:
        print("Usage:")
        print("  python main.py web   ← start web UI")


if __name__ == "__main__":
    main()