"""
FinSight RAG — Demo Ingestion Script
Usage: python scripts/ingest_demo.py --tickers AAPL MSFT JPM --years 2021 2022 2023
"""
import argparse
import asyncio
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from loguru import logger
from embeddings.chroma_store import ChromaStore
from embeddings.indexer import Indexer
from ingestion.pipeline import IngestionPipeline


async def main():
    parser = argparse.ArgumentParser(description="FinSight RAG Demo Ingestion")
    parser.add_argument("--tickers", nargs="+", default=["AAPL", "MSFT", "JPM"],
                        help="Ticker symbols to ingest")
    parser.add_argument("--years", nargs="+", type=int, default=[2022, 2023],
                        help="Fiscal years to ingest")
    parser.add_argument("--filing-types", nargs="+", default=["10-K"],
                        help="Filing types (10-K, 10-Q)")
    parser.add_argument("--data-dir", default="./data/raw", help="Raw data directory")
    args = parser.parse_args()

    logger.info(f"Starting demo ingestion: tickers={args.tickers}, years={args.years}")

    # Initialize components
    store = ChromaStore()
    indexer = Indexer(chroma_store=store)
    pipeline = IngestionPipeline(data_dir=args.data_dir)

    # Run ingestion
    summary = await pipeline.run_batch(
        tickers=args.tickers,
        filing_types=args.filing_types,
        years=args.years,
        indexer=indexer,
    )

    logger.success(
        f"\n{'='*50}\n"
        f"✅ Ingestion Complete!\n"
        f"   Filings processed: {summary['total_filings']}\n"
        f"   Chunks indexed: {summary['total_chunks']}\n"
        f"   Errors: {len(summary['errors'])}\n"
        f"{'='*50}"
    )

    if summary["errors"]:
        logger.warning(f"Errors encountered: {summary['errors']}")


if __name__ == "__main__":
    asyncio.run(main())
