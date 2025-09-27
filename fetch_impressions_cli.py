#!/usr/bin/env python3
"""
CLI script for fetching product keyword impressions data in batches.
"""

import argparse
import sys
from pathlib import Path

from src.impressions_batch_fetcher import ProductKeywordImpressionsBatchFetcher


def main():
    """Main CLI function."""
    parser = argparse.ArgumentParser(
        description="Fetch product keyword impressions data from database and save to CSV files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Get total count
  python fetch_impressions_cli.py --count

  # Get date range
  python fetch_impressions_cli.py --date-range

  # Get statistics
  python fetch_impressions_cli.py --stats

  # Fetch single batch
  python fetch_impressions_cli.py --single-batch --limit 1000 --offset 0

  # Fetch all data in batches
  python fetch_impressions_cli.py --fetch-all --batch-size 100000 --max-batches 100 --output-dir data/impressions

  # Fetch data for specific date
  python fetch_impressions_cli.py --fetch-all --date-filter 2024-01-01 --batch-size 5000

  # Test with limited batches
  python fetch_impressions_cli.py --fetch-all --max-batches 3 --batch-size 1000

  # Get stats for specific date
  python fetch_impressions_cli.py --stats --date-filter 2024-01-01
        """,
    )

    # Action group - mutually exclusive
    action_group = parser.add_mutually_exclusive_group(required=True)
    action_group.add_argument(
        "--count", action="store_true", help="Get total count of records"
    )
    action_group.add_argument(
        "--date-range", action="store_true", help="Get date range of available data"
    )
    action_group.add_argument(
        "--stats", action="store_true", help="Get detailed statistics about the data"
    )
    action_group.add_argument(
        "--single-batch", action="store_true", help="Fetch a single batch"
    )
    action_group.add_argument(
        "--fetch-all", action="store_true", help="Fetch all data in batches"
    )

    # Common options
    parser.add_argument(
        "--date-filter", type=str, help="Filter by specific date (YYYY-MM-DD format)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="impressions_batches",
        help="Output directory for CSV files (default: impressions_batches)",
    )

    # Single batch options
    parser.add_argument(
        "--limit",
        type=int,
        default=10000,
        help="Number of records per batch (default: 10000)",
    )
    parser.add_argument(
        "--offset", type=int, default=0, help="Starting offset (default: 0)"
    )
    parser.add_argument("--batch-name", type=str, help="Custom name for batch file")

    # Fetch all options
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10000,
        help="Size of each batch when fetching all (default: 10000)",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        help="Maximum number of batches to process (for testing)",
    )

    args = parser.parse_args()

    # Initialize fetcher
    try:
        fetcher = ProductKeywordImpressionsBatchFetcher()
        print("Connected to database successfully.")
    except Exception as e:
        print(f"Error connecting to database: {e}")
        sys.exit(1)

    try:
        if args.count:
            # Get count
            count = fetcher.get_count(date_filter=args.date_filter)
            if args.date_filter:
                print(f"Records for {args.date_filter}: {count:,}")
            else:
                print(f"Total records: {count:,}")

        elif args.date_range:
            # Get date range
            min_date, max_date = fetcher.get_date_range()
            print(f"Date range: {min_date} to {max_date}")

        elif args.stats:
            # Get statistics
            stats = fetcher.get_stats(date_filter=args.date_filter)
            if stats:
                print("\nDetailed Statistics:")
                print(
                    f"  Records per unique product: {stats['total_records'] / max(stats['unique_products'], 1):.1f}"
                )
                print(
                    f"  Records per unique keyword: {stats['total_records'] / max(stats['unique_keywords'], 1):.1f}"
                )
                if stats["total_impressions"] > 0:
                    print("  Impression distribution:")
                    print(f"    - Average per record: {stats['avg_impressions']:.1f}")
                    print(
                        f"    - Range: {stats['min_impressions']:,} - {stats['max_impressions']:,}"
                    )

        elif args.single_batch:
            # Fetch single batch
            print(f"Fetching single batch: limit={args.limit}, offset={args.offset}")
            if args.date_filter:
                print(f"Date filter: {args.date_filter}")

            filepath = fetcher.fetch_batch(
                limit=args.limit,
                offset=args.offset,
                output_dir=args.output_dir,
                batch_name=args.batch_name,
                date_filter=args.date_filter,
            )

            print(f"Batch saved to: {filepath}")

            # Show file size and sample data
            file_path = Path(filepath)
            if file_path.exists():
                size_mb = file_path.stat().st_size / (1024 * 1024)
                print(f"File size: {size_mb:.2f} MB")

                # Show sample of data
                import pandas as pd

                df = pd.read_csv(filepath)
                if len(df) > 0:
                    print(f"\nSample data ({len(df)} records):")
                    print(df.head(3).to_string(index=False))
                    print(f"\nColumns: {list(df.columns)}")

        elif args.fetch_all:
            # Fetch all data
            print("Fetching all impressions data in batches...")
            print(f"Batch size: {args.batch_size}")
            print(f"Output directory: {args.output_dir}")
            if args.date_filter:
                print(f"Date filter: {args.date_filter}")
            if args.max_batches:
                print(f"Max batches: {args.max_batches}")

            files = fetcher.fetch_all(
                batch_size=args.batch_size,
                output_dir=args.output_dir,
                date_filter=args.date_filter,
                max_batches=args.max_batches,
            )

            print(f"\nCompleted! Created {len(files)} files:")
            total_size = 0
            total_records = 0
            for file in files:
                file_path = Path(file)
                if file_path.exists():
                    size_mb = file_path.stat().st_size / (1024 * 1024)
                    total_size += size_mb

                    # Count records
                    import pandas as pd

                    df = pd.read_csv(file)
                    records = len(df)
                    total_records += records

                    print(f"  - {file} ({size_mb:.2f} MB, {records:,} records)")

            print("\nSummary:")
            print(f"  Total files: {len(files)}")
            print(f"  Total size: {total_size:.2f} MB")
            print(f"  Total records: {total_records:,}")
            if total_records > 0:
                print(f"  Average records per file: {total_records / len(files):.0f}")

    except KeyboardInterrupt:
        print("\nOperation cancelled by user.")
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)
    finally:
        fetcher.close()


if __name__ == "__main__":
    main()
