"""Start the API on your own machine.

Usage:  python scripts/serve_api.py [--port 8000]
Then open http://127.0.0.1:8000/docs. The first /ask is slow: models load on first use.
There is no authentication, so it listens on localhost only.
"""

import argparse

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the self-healing RAG API.")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run("shrag.api.app:create_default_app", factory=True, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
