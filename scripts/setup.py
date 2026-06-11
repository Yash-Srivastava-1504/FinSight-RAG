"""
FinSight RAG — Setup Script
Initializes DB, ChromaDB collections, and validates env config.
Run once after: cp .env.example .env && docker-compose up -d postgres chromadb
"""
import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from loguru import logger


async def main():
    print("🔧 FinSight RAG Setup")
    print("=" * 40)

    # 1. Check required env vars
    required_vars = ["ANTHROPIC_API_KEY", "DATABASE_URL"]
    missing = [v for v in required_vars if not os.getenv(v)]
    if missing:
        logger.warning(f"Missing env vars: {missing}. Add them to .env")
    else:
        logger.success("✓ Environment variables configured")

    # 2. Create data directories
    dirs = ["./data/raw", "./data/chromadb", "./data/processed"]
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
    logger.success("✓ Data directories created")

    # 3. Initialize PostgreSQL tables
    try:
        from db.connection import create_tables
        await create_tables()
        logger.success("✓ PostgreSQL tables created")
    except Exception as e:
        logger.error(f"DB setup failed (is PostgreSQL running?): {e}")

    # 4. Initialize ChromaDB collections
    try:
        from embeddings.chroma_store import ChromaStore, COLLECTION_10K, COLLECTION_10Q
        store = ChromaStore()
        store.get_collection("10-K")
        store.get_collection("10-Q")
        logger.success("✓ ChromaDB collections initialized")
    except Exception as e:
        logger.error(f"ChromaDB setup failed: {e}")

    print("\n✅ Setup complete! Next:")
    print("   python scripts/ingest_demo.py --tickers AAPL MSFT JPM --years 2022 2023")
    print("   uvicorn api.main:app --reload")
    print("   streamlit run ui/app.py")


if __name__ == "__main__":
    asyncio.run(main())
