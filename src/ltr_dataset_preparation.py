"""
Learning to Rank Dataset Preparation for XGBoost

This module prepares training data for learning-to-rank models by:
1. Loading clicks and impressions data from CSV batches
2. Creating binary labels (1 for clicks, 0 for impressions without clicks)
3. Grouping by keyword to assign query IDs (qid)
4. Formatting data for XGBoost learning-to-rank training

Data format output:
qid    label    features...
1      1        feature1, feature2, ...
1      0        feature1, feature2, ...
2      1        feature1, feature2, ...
2      0        feature1, feature2, ...
"""

import logging
from pathlib import Path
from typing import List, Optional

import pandas as pd

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LTRDatasetPreparator:
    """Prepares learning-to-rank datasets from clicks and impressions data."""

    def __init__(self, data_dir: str = "/Users/mjaliz/basalam/learning-to-rank/data"):
        """
        Initialize the dataset preparator.

        Args:
            data_dir: Path to the data directory containing clicks/ and impressions/ subdirectories
        """
        self.data_dir = Path(data_dir)
        self.clicks_dir = self.data_dir / "clicks"
        self.impressions_dir = self.data_dir / "impressions"

        # Validate directories exist
        if not self.clicks_dir.exists():
            raise FileNotFoundError(f"Clicks directory not found: {self.clicks_dir}")
        if not self.impressions_dir.exists():
            raise FileNotFoundError(
                f"Impressions directory not found: {self.impressions_dir}"
            )

    def load_clicks_data(self) -> pd.DataFrame:
        """
        Load and combine all clicks data from CSV batches.

        Returns:
            Combined DataFrame with all clicks data
        """
        logger.info("Loading clicks data...")

        clicks_files = list(self.clicks_dir.glob("*.csv"))
        if not clicks_files:
            raise FileNotFoundError(f"No CSV files found in {self.clicks_dir}")

        logger.info(f"Found {len(clicks_files)} clicks batch files")

        clicks_dfs = []
        for file in clicks_files:
            try:
                df = pd.read_csv(file)
                clicks_dfs.append(df)
                logger.debug(f"Loaded {len(df)} records from {file.name}")
            except Exception as e:
                logger.warning(f"Failed to load {file.name}: {e}")

        if not clicks_dfs:
            raise ValueError("No valid clicks data could be loaded")

        clicks_df = pd.concat(clicks_dfs, ignore_index=True)
        logger.info(f"Total clicks records loaded: {len(clicks_df):,}")

        return clicks_df

    def load_impressions_data(self) -> pd.DataFrame:
        """
        Load and combine all impressions data from CSV batches.

        Returns:
            Combined DataFrame with all impressions data
        """
        logger.info("Loading impressions data...")

        impressions_files = list(self.impressions_dir.glob("*.csv"))
        if not impressions_files:
            raise FileNotFoundError(f"No CSV files found in {self.impressions_dir}")

        logger.info(f"Found {len(impressions_files)} impressions batch files")

        impressions_dfs = []
        for file in impressions_files:
            try:
                df = pd.read_csv(file)
                impressions_dfs.append(df)
                logger.debug(f"Loaded {len(df)} records from {file.name}")
            except Exception as e:
                logger.warning(f"Failed to load {file.name}: {e}")

        if not impressions_dfs:
            raise ValueError("No valid impressions data could be loaded")

        impressions_df = pd.concat(impressions_dfs, ignore_index=True)
        logger.info(f"Total impressions records loaded: {len(impressions_df):,}")

        return impressions_df

    def create_ltr_dataset(
        self,
        max_negatives_per_query: Optional[int] = None,
        min_impressions_for_negative: int = 1,
    ) -> pd.DataFrame:
        """
        Create learning-to-rank dataset with binary labels.

        Args:
            max_negatives_per_query: Maximum number of negative samples per query (keyword).
                                   If None, includes all negatives.
            min_impressions_for_negative: Minimum impression count for negative samples

        Returns:
            DataFrame with columns: qid, keyword, product_id, label, and other features
        """
        logger.info("Creating learning-to-rank dataset...")

        # Load data
        clicks_df = self.load_clicks_data()
        impressions_df = self.load_impressions_data()

        # Create positive samples (clicks)
        logger.info("Creating positive samples from clicks data...")
        positive_samples = clicks_df.copy()
        positive_samples["label"] = 1

        # Add any missing columns with default values
        if "impression_count" not in positive_samples.columns:
            positive_samples["impression_count"] = (
                0  # Will be updated if we merge with impressions
            )

        logger.info(f"Created {len(positive_samples):,} positive samples")

        # Create set of clicked (keyword, product_id) pairs for efficient lookup
        clicked_pairs = set(
            zip(clicks_df["keyword"].str.lower().str.strip(), clicks_df["product_id"])
        )
        logger.info(
            f"Found {len(clicked_pairs):,} unique clicked (keyword, product_id) pairs"
        )

        # Create negative samples (impressions without clicks)
        logger.info("Creating negative samples from impressions data...")

        # Filter impressions by minimum count
        impressions_filtered = impressions_df[
            impressions_df["impression_count"] >= min_impressions_for_negative
        ].copy()

        # Normalize keywords for comparison (lowercase, strip whitespace)
        impressions_filtered["keyword_normalized"] = (
            impressions_filtered["keyword"].str.lower().str.strip()
        )

        # Filter out impressions that have corresponding clicks
        negative_mask = ~impressions_filtered.apply(
            lambda row: (row["keyword_normalized"], row["product_id"]) in clicked_pairs,
            axis=1,
        )

        negative_samples = impressions_filtered[negative_mask].copy()
        negative_samples["label"] = 0

        # Add missing columns for consistency
        if "click_count" not in negative_samples.columns:
            negative_samples["click_count"] = 0
        if "avg_position_clicked" not in negative_samples.columns:
            negative_samples["avg_position_clicked"] = None

        # Drop the normalized keyword column
        negative_samples = negative_samples.drop("keyword_normalized", axis=1)

        logger.info(f"Created {len(negative_samples):,} negative samples")

        # Sample negatives per query if specified
        if max_negatives_per_query is not None:
            logger.info(
                f"Sampling max {max_negatives_per_query} negatives per keyword..."
            )
            negative_samples = (
                negative_samples.groupby("keyword")
                .apply(
                    lambda x: x.sample(
                        min(len(x), max_negatives_per_query), random_state=42
                    )
                )
                .reset_index(drop=True)
            )
            logger.info(f"Sampled down to {len(negative_samples):,} negative samples")

        # Combine positive and negative samples
        logger.info("Combining positive and negative samples...")

        # Ensure consistent column order
        common_columns = ["date_", "product_id", "keyword", "label"]

        # Add optional columns if they exist in both
        optional_columns = ["impression_count", "click_count", "avg_position_clicked"]
        for col in optional_columns:
            if col in positive_samples.columns and col in negative_samples.columns:
                common_columns.append(col)

        # Select only common columns
        positive_final = positive_samples[common_columns]
        negative_final = negative_samples[common_columns]

        # Combine datasets
        combined_df = pd.concat([positive_final, negative_final], ignore_index=True)

        # Create query IDs (qid) based on keywords
        logger.info("Assigning query IDs (qid) based on keywords...")
        unique_keywords = combined_df["keyword"].unique()
        keyword_to_qid = {
            keyword: idx + 1 for idx, keyword in enumerate(unique_keywords)
        }
        combined_df["qid"] = combined_df["keyword"].map(keyword_to_qid)

        # Sort by qid and then by label (positive samples first)
        combined_df = combined_df.sort_values(["qid", "label"], ascending=[True, False])
        combined_df = combined_df.reset_index(drop=True)

        # Log statistics
        logger.info("Dataset statistics:")
        logger.info(f"  Total samples: {len(combined_df):,}")
        logger.info(
            f"  Positive samples: {len(combined_df[combined_df['label'] == 1]):,}"
        )
        logger.info(
            f"  Negative samples: {len(combined_df[combined_df['label'] == 0]):,}"
        )
        logger.info(f"  Unique keywords (queries): {len(unique_keywords):,}")

        # Show label distribution per query
        query_stats = (
            combined_df.groupby("qid")
            .agg({"label": ["count", "sum"], "keyword": "first"})
            .round(2)
        )
        query_stats.columns = ["total_samples", "positive_samples", "keyword"]
        query_stats["negative_samples"] = (
            query_stats["total_samples"] - query_stats["positive_samples"]
        )

        logger.info("\nSample query statistics:")
        logger.info(query_stats.head(10).to_string())

        return combined_df

    def prepare_xgboost_format(
        self, dataset_df: pd.DataFrame, feature_columns: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Prepare dataset in XGBoost learning-to-rank format.

        Args:
            dataset_df: Dataset DataFrame from create_ltr_dataset()
            feature_columns: List of column names to use as features.
                           If None, uses numeric columns except qid, label, and keyword.

        Returns:
            DataFrame with columns: qid, label, keyword, feature1, feature2, ...
        """
        logger.info("Preparing XGBoost learning-to-rank format...")

        # Select feature columns
        if feature_columns is None:
            # Use numeric columns except qid, label, and keyword
            numeric_columns = dataset_df.select_dtypes(
                include=["number"]
            ).columns.tolist()
            feature_columns = [
                col for col in numeric_columns if col not in ["qid", "label"]
            ]

        # Validate feature columns exist
        missing_features = [
            col for col in feature_columns if col not in dataset_df.columns
        ]
        if missing_features:
            raise ValueError(
                f"Feature columns not found in dataset: {missing_features}"
            )

        logger.info(f"Using {len(feature_columns)} features: {feature_columns}")

        # Create XGBoost format: qid, label, keyword, features
        # Always include keyword for reference even though it's not used in training
        base_columns = ["qid", "label"]
        if "keyword" in dataset_df.columns:
            base_columns.append("keyword")

        xgb_columns = base_columns + feature_columns
        xgb_df = dataset_df[xgb_columns].copy()

        # Handle missing values in features
        for col in feature_columns:
            if xgb_df[col].isnull().any():
                logger.warning(
                    f"Found missing values in feature '{col}', filling with 0"
                )
                xgb_df[col] = xgb_df[col].fillna(0)

        logger.info(f"XGBoost format dataset shape: {xgb_df.shape}")
        logger.info(f"Columns: {list(xgb_df.columns)}")

        return xgb_df

    def save_dataset(
        self, dataset_df: pd.DataFrame, output_path: str, format: str = "csv"
    ) -> str:
        """
        Save the prepared dataset to file.

        Args:
            dataset_df: Prepared dataset DataFrame
            output_path: Path to save the dataset
            format: Output format ('csv' or 'libsvm')

        Returns:
            Path to the saved file
        """
        output_path = Path(output_path)

        if format.lower() == "csv":
            dataset_df.to_csv(output_path, index=False)
            logger.info(f"Dataset saved as CSV: {output_path}")
        elif format.lower() == "libsvm":
            # Convert to LibSVM format for XGBoost
            self._save_libsvm_format(dataset_df, output_path)
            logger.info(f"Dataset saved as LibSVM: {output_path}")
        else:
            raise ValueError(f"Unsupported format: {format}. Use 'csv' or 'libsvm'")

        return str(output_path)

    def _save_libsvm_format(self, dataset_df: pd.DataFrame, output_path: Path):
        """Save dataset in LibSVM format for XGBoost learning-to-rank."""
        with open(output_path, "w") as f:
            for _, row in dataset_df.iterrows():
                # LibSVM format: label qid:qid_value feature_idx:feature_value ...
                label = int(row["label"])
                qid = int(row["qid"])

                # Get features (numeric columns except qid and label)
                features = []
                feature_idx = 1
                for col in dataset_df.columns:
                    if col not in [
                        "qid",
                        "label",
                        "keyword",
                    ]:  # Skip non-feature columns
                        value = row[col]
                        # Only include numeric values that are not null and not zero
                        if (
                            pd.notna(value)
                            and pd.api.types.is_numeric_dtype(dataset_df[col])
                            and value != 0
                        ):
                            features.append(f"{feature_idx}:{value}")
                        feature_idx += 1

                # Write line: label qid:qid_value feature_idx:feature_value ...
                line = f"{label} qid:{qid}"
                if features:
                    line += " " + " ".join(features)
                f.write(line + "\n")


def create_ltr_dataset_simple(
    data_dir: str = "/Users/mjaliz/basalam/learning-to-rank/data",
    output_path: str = "ltr_dataset.csv",
    max_negatives_per_query: Optional[int] = None,
) -> str:
    """
    Simple function to create learning-to-rank dataset with default settings.

    Args:
        data_dir: Path to data directory containing clicks/ and impressions/
        output_path: Path to save the output dataset
        max_negatives_per_query: Maximum negative samples per keyword (None = all)

    Returns:
        Path to the saved dataset file
    """
    preparator = LTRDatasetPreparator(data_dir)

    # Create dataset
    dataset_df = preparator.create_ltr_dataset(
        max_negatives_per_query=max_negatives_per_query
    )

    # Prepare XGBoost format with available numeric features
    xgb_df = preparator.prepare_xgboost_format(dataset_df)

    # Save dataset
    saved_path = preparator.save_dataset(xgb_df, output_path)

    return saved_path


if __name__ == "__main__":
    # Example usage
    logger.info("Creating learning-to-rank dataset...")

    try:
        # Create dataset with max 1000 negative samples per query for testing
        output_file = create_ltr_dataset_simple(
            max_negatives_per_query=1000,
            output_path="hoosha_ltr_dataset.csv",  # Using project name from memory
        )

        logger.info(f"Dataset creation completed! Saved to: {output_file}")

        # Load and show sample of the created dataset
        sample_df = pd.read_csv(output_file)
        logger.info(f"\nDataset shape: {sample_df.shape}")
        logger.info(f"Columns: {list(sample_df.columns)}")
        logger.info("\nFirst 10 rows:")
        logger.info(sample_df.head(10).to_string())

    except Exception as e:
        logger.error(f"Error creating dataset: {e}")
        raise
