import sys
import uuid
import json
import argparse
import uvicorn
from langchain_core.messages import HumanMessage, AIMessage, AIMessageChunk, BaseMessage

from src.config import settings
from src.core.logging import logger
from src.db.ingest import ensure_data_ready
from src.agent.graph import get_agent

def run_cli():
    """Production CLI interface for interactive terminal testing."""
    ensure_data_ready()
    agent = get_agent()

    session_id = f"cli_{uuid.uuid4().hex[:8]}"
    cli_config = {"configurable": {"thread_id": session_id}}

    print("=" * 65)
    print(f"{settings.APP_NAME} v{settings.APP_VERSION}")
    print("Mode: Interactive Terminal CLI")
    print(f"Session ID: {session_id}")
    print("Type 'quit' or 'exit' to end session.")
    print("=" * 65)

    while True:
        try:
            user_input = input("\nUser: ").strip()
            if not user_input or user_input.lower() in ["quit", "exit"]:
                logger.info("[Session] User requested exit.")
                break

            logger.info(f"[Session User Input]: {user_input}")
            print("\nAssistant: ", end="", flush=True)
            accumulated_chunks = []
            for msg, metadata in agent.stream(
                {"messages": [HumanMessage(content=user_input)]},
                stream_mode="messages",
                config=cli_config
            ):
                node = metadata.get("langgraph_node", "")
                if node == "format_final_response" and isinstance(msg, (AIMessage, AIMessageChunk)) and not isinstance(msg, HumanMessage):
                    if msg.content:
                        accumulated_chunks.append(msg.content)

            full_reply = "".join(accumulated_chunks)
            if full_reply:
                try:
                    parsed = json.loads(full_reply)
                    if isinstance(parsed, dict) and "summary" in parsed:
                        print(parsed["summary"])
                        if parsed.get("data"):
                            print(f"\n[Data Payload]:\n{json.dumps(parsed['data'], indent=2)}")
                        if parsed.get("recommended_actions"):
                            print("\n[Recommended Actions]:")
                            for act in parsed["recommended_actions"]:
                                print(f" - {act}")
                    else:
                        print(full_reply)
                except Exception:
                    print(full_reply)
            print()
            logger.info(f"[Session Bot Output]: Length={len(full_reply)} chars")
        except KeyboardInterrupt:
            logger.info("[Session] KeyboardInterrupt detected. Shutting down.")
            break
        except Exception as err:
            logger.error(f"[Session Error]: {err}", exc_info=True)
            print(f"\nError: {err}")

def run_server():
    """Starts production FastAPI web service with Uvicorn."""
    print(f"Starting {settings.APP_NAME} server on http://{settings.HOST}:{settings.PORT}")
    print(f"API Docs available at: http://{settings.HOST}:{settings.PORT}/docs")
    uvicorn.run(
        "src.api.routes:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG
    )

def main():
    parser = argparse.ArgumentParser(description=f"{settings.APP_NAME} Entrypoint")
    parser.add_argument("--serve", action="store_true", help="Run as FastAPI HTTP server")
    parser.add_argument("--cli", action="store_true", help="Run interactive terminal CLI (default)")
    parser.add_argument("--reindex", action="store_true", help="Force reindexing of SQLite and ChromaDB")
    args = parser.parse_args()

    if args.reindex:
        ensure_data_ready(force_reindex=True)
        if not args.serve and not args.cli:
            return

    if args.serve:
        run_server()
    else:
        run_cli()

if __name__ == "__main__":
    main()

