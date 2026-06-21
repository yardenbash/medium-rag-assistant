"""
Ingestion entry point.

Usage:
    # Test with 50 articles first 
    python scripts/ingest.py data/medium-english-50mb.csv --limit 50

    # Scale up once pipeline is verified
    python scripts/ingest.py data/medium-english-50mb.csv --limit 500 --force
"""
import argparse
import os
import sys

from dotenv import load_dotenv

# Allow running from project root: python scripts/ingest.py 
sys.path.insert(0, os.path.dirname(__file__))

# Load .env
load_dotenv()

from scripts.data_loader import DataLoader  


def main():
    parser = argparse.ArgumentParser(description="Embed Medium articles into Pinecone.")
    parser.add_argument(
        "csv_path",
        default=os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "medium-english-50mb.csv"), 
        help="Path to medium-english-50mb.csv")
    parser.add_argument(
        "--limit",
        type=int,
        default=50,
        help="Max number of articles to embed (default: 50 for safe testing)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Embed the entire CSV with no limit (overrides --limit)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Override budget guard and re-embed even if vectors already exist",
    )
    args = parser.parse_args()

    # --all overrides --limit; None means "no limit"
    limit = None if args.all else args.limit

    # Checks csv exists
    if not os.path.exists(args.csv_path):
        print(f"Error: CSV file not found: {args.csv_path}")
        sys.exit(1)

    # Start ingestion
    print(f"Starting ingestion: {args.csv_path}  limit={limit}  force={args.force}")
    loader = DataLoader()
    loader.upload(args.csv_path, limit=limit, force=args.force)
    print("Done.")


if __name__ == "__main__":
    main()
