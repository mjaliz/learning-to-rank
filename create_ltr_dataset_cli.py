#!/usr/bin/env python3
"""
CLI script to create learning-to-rank dataset from clicks and impressions data.

Usage:
    python create_ltr_dataset_cli.py [options]

Examples:
    # Create dataset with default settings
    python create_ltr_dataset_cli.py

    # Create dataset with custom output path and limit negatives
    python create_ltr_dataset_cli.py --output my_dataset.csv --max-negatives 500

    # Create dataset in LibSVM format for XGBoost
    python create_ltr_dataset_cli.py --format libsvm --output dataset.libsvm
"""

import argparse
import sys
from pathlib import Path

# Add src directory to path
sys.path.append(str(Path(__file__).parent / "src"))

from ltr_dataset_preparation import LTRDatasetPreparator


def main():
    parser = argparse.ArgumentParser(
        description="Create learning-to-rank dataset from clicks and impressions data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s                                    # Default settings
  %(prog)s --output my_dataset.csv           # Custom output file
  %(prog)s --max-negatives 500               # Limit negative samples per query
  %(prog)s --format libsvm                   # Output in LibSVM format
  %(prog)s --data-dir /path/to/data          # Custom data directory
        """,
    )

    parser.add_argument(
        "--data-dir",
        type=str,
        default="/Users/mjaliz/basalam/learning-to-rank/data",
        help="Path to data directory containing clicks/ and impressions/ subdirectories",
    )

    parser.add_argument(
        "--output",
        type=str,
        default="hoosha_ltr_dataset.csv",
        help="Output file path for the dataset (default: hoosha_ltr_dataset.csv)",
    )

    parser.add_argument(
        "--format",
        choices=["csv", "libsvm"],
        default="csv",
        help="Output format: csv or libsvm (default: csv)",
    )

    parser.add_argument(
        "--max-negatives",
        type=int,
        default=None,
        help="Maximum number of negative samples per query/keyword (default: no limit)",
    )

    parser.add_argument(
        "--min-impressions",
        type=int,
        default=1,
        help="Minimum impression count for negative samples (default: 1)",
    )

    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")

    args = parser.parse_args()

    # Setup logging level
    import logging

    if args.verbose:
        logging.basicConfig(level=logging.DEBUG, format="%(levelname)s: %(message)s")
    else:
        logging.basicConfig(level=logging.INFO, format="%(message)s")

    try:
        print("Creating learning-to-rank dataset...")
        print(f"Data directory: {args.data_dir}")
        print(f"Output file: {args.output}")
        print(f"Format: {args.format}")
        if args.max_negatives:
            print(f"Max negatives per query: {args.max_negatives:,}")
        print(f"Min impressions for negatives: {args.min_impressions}")
        print()

        # Initialize preparator
        preparator = LTRDatasetPreparator(args.data_dir)

        # Create dataset
        dataset_df = preparator.create_ltr_dataset(
            max_negatives_per_query=args.max_negatives,
            min_impressions_for_negative=args.min_impressions,
        )

        # Prepare XGBoost format
        xgb_df = preparator.prepare_xgboost_format(dataset_df)

        # Save dataset
        saved_path = preparator.save_dataset(xgb_df, args.output, args.format)

        print("\n✅ Dataset creation completed successfully!")
        print(f"📁 Saved to: {saved_path}")
        print(f"📊 Dataset shape: {xgb_df.shape}")
        print(f"🏷️  Positive samples: {len(xgb_df[xgb_df['label'] == 1]):,}")
        print(f"🏷️  Negative samples: {len(xgb_df[xgb_df['label'] == 0]):,}")
        print(f"🔍 Unique queries: {xgb_df['qid'].nunique():,}")

        # Show sample data
        print("\n📋 Sample data:")
        print(xgb_df.head(10).to_string(index=False))

    except Exception as e:
        print(f"❌ Error creating dataset: {e}")
        if args.verbose:
            import traceback

            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
