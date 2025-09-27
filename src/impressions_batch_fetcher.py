"""
Module for fetching data from product_keyword_impressions table in batches and saving to CSV files.
"""

import os
from typing import Optional
from urllib.parse import quote_plus

import pandas as pd
from sqlalchemy import create_engine

from src.confg import settings


class ProductKeywordImpressionsBatchFetcher:
    """Class to handle batch fetching of product keyword impressions data."""

    def __init__(self):
        """Initialize database connection."""
        # Database connection info
        db_host = settings.POSTGRES_HOST
        db_name = settings.POSTGRES_DB
        db_user = settings.POSTGRES_USER
        db_password = settings.POSTGRES_PASSWORD
        db_port = settings.POSTGRES_PORT

        # URL encode credentials to handle special characters
        encoded_user = quote_plus(db_user)
        encoded_password = quote_plus(db_password)
        database_url = f"postgresql://{encoded_user}:{encoded_password}@{db_host}:{db_port}/{db_name}"

        self.engine = create_engine(database_url)

    def fetch_batch(
        self,
        limit: int = 10000,
        offset: int = 0,
        output_dir: str = "impressions_batches",
        batch_name: Optional[str] = None,
        date_filter: Optional[str] = None,
    ) -> str:
        """
        Fetch data from product_keyword_impressions table with pagination and save to CSV.

        Args:
            limit: Number of records to fetch per batch
            offset: Starting offset for the batch
            output_dir: Directory to save CSV files
            batch_name: Custom name for the batch file (optional)
            date_filter: Date filter in format 'YYYY-MM-DD' (optional)

        Returns:
            Path to the saved CSV file
        """
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)

        # Build the query
        base_query = """
        SELECT 
            date_,
            product_id,
            keyword,
            impression_count
        FROM search_worker.product_keyword_impressions
        """

        # Add date filter if provided
        where_clause = ""
        if date_filter:
            where_clause = f"WHERE date_ = '{date_filter}'"

        # Complete query with pagination
        query = f"""
        {base_query}
        {where_clause}
        ORDER BY date_ DESC, product_id, keyword
        LIMIT {limit} OFFSET {offset}
        """

        try:
            # Execute query and fetch data
            df = pd.read_sql_query(query, self.engine)

            # Generate filename
            if batch_name:
                filename = f"{batch_name}_offset_{offset}_limit_{limit}.csv"
            else:
                date_suffix = f"_date_{date_filter}" if date_filter else ""
                filename = f"product_keyword_impressions_batch{date_suffix}_offset_{offset}_limit_{limit}.csv"

            filepath = os.path.join(output_dir, filename)

            # Save to CSV
            df.to_csv(filepath, index=False)

            print(f"Batch saved: {filepath} ({len(df)} records)")
            return filepath

        except Exception as e:
            print(f"Error fetching batch (offset={offset}, limit={limit}): {e}")
            raise

    def fetch_all(
        self,
        batch_size: int = 10000,
        output_dir: str = "impressions_batches",
        date_filter: Optional[str] = None,
        max_batches: Optional[int] = None,
    ) -> list[str]:
        """
        Fetch all data from product_keyword_impressions table in batches.

        Args:
            batch_size: Size of each batch
            output_dir: Directory to save CSV files
            date_filter: Date filter in format 'YYYY-MM-DD' (optional)
            max_batches: Maximum number of batches to process (optional, for testing)

        Returns:
            List of paths to saved CSV files
        """
        saved_files = []
        offset = 0
        batch_number = 0

        print(f"Starting batch processing with batch_size={batch_size}")
        if date_filter:
            print(f"Filtering by date: {date_filter}")

        while True:
            # Check max_batches limit
            if max_batches and batch_number >= max_batches:
                print(f"Reached maximum batch limit: {max_batches}")
                break

            try:
                # Fetch batch
                batch_name = f"batch_{batch_number:04d}"
                filepath = self.fetch_batch(
                    limit=batch_size,
                    offset=offset,
                    output_dir=output_dir,
                    batch_name=batch_name,
                    date_filter=date_filter,
                )

                # Check if we got any data
                df = pd.read_csv(filepath)
                if len(df) == 0:
                    print("No more data to fetch. Processing complete.")
                    # Remove empty file
                    os.remove(filepath)
                    break

                saved_files.append(filepath)

                # Move to next batch
                offset += batch_size
                batch_number += 1

                # If we got less than batch_size records, we're done
                if len(df) < batch_size:
                    print("Reached end of data. Processing complete.")
                    break

            except Exception as e:
                print(f"Error processing batch {batch_number}: {e}")
                break

        print(f"Processed {batch_number} batches, saved {len(saved_files)} files")
        return saved_files

    def get_count(self, date_filter: Optional[str] = None) -> int:
        """
        Get total count of records in product_keyword_impressions table.

        Args:
            date_filter: Date filter in format 'YYYY-MM-DD' (optional)

        Returns:
            Total number of records
        """
        base_query = (
            "SELECT COUNT(*) as total FROM search_worker.product_keyword_impressions"
        )

        if date_filter:
            query = f"{base_query} WHERE date_ = '{date_filter}'"
        else:
            query = base_query

        try:
            result = pd.read_sql_query(query, self.engine)
            total_count = result["total"].iloc[0]
            print(f"Total records in product_keyword_impressions: {total_count:,}")
            if date_filter:
                print(f"For date {date_filter}: {total_count:,} records")
            return total_count
        except Exception as e:
            print(f"Error getting count: {e}")
            return 0

    def get_date_range(self) -> tuple[str, str]:
        """
        Get the date range of data in the table.

        Returns:
            Tuple of (min_date, max_date) as strings
        """
        query = """
        SELECT 
            MIN(date_) as min_date,
            MAX(date_) as max_date
        FROM search_worker.product_keyword_impressions
        """

        try:
            result = pd.read_sql_query(query, self.engine)
            min_date = str(result["min_date"].iloc[0])
            max_date = str(result["max_date"].iloc[0])
            print(f"Date range: {min_date} to {max_date}")
            return min_date, max_date
        except Exception as e:
            print(f"Error getting date range: {e}")
            return "", ""

    def get_stats(self, date_filter: Optional[str] = None) -> dict:
        """
        Get statistics about the impressions data.

        Args:
            date_filter: Date filter in format 'YYYY-MM-DD' (optional)

        Returns:
            Dictionary with statistics
        """
        base_query = """
        SELECT 
            COUNT(*) as total_records,
            COUNT(DISTINCT product_id) as unique_products,
            COUNT(DISTINCT keyword) as unique_keywords,
            AVG(impression_count) as avg_impressions,
            SUM(impression_count) as total_impressions,
            MIN(impression_count) as min_impressions,
            MAX(impression_count) as max_impressions
        FROM search_worker.product_keyword_impressions
        """

        if date_filter:
            query = f"{base_query} WHERE date_ = '{date_filter}'"
        else:
            query = base_query

        try:
            result = pd.read_sql_query(query, self.engine)
            stats = {
                "total_records": int(result["total_records"].iloc[0]),
                "unique_products": int(result["unique_products"].iloc[0]),
                "unique_keywords": int(result["unique_keywords"].iloc[0]),
                "avg_impressions": float(result["avg_impressions"].iloc[0])
                if result["avg_impressions"].iloc[0]
                else 0,
                "total_impressions": int(result["total_impressions"].iloc[0])
                if result["total_impressions"].iloc[0]
                else 0,
                "min_impressions": int(result["min_impressions"].iloc[0])
                if result["min_impressions"].iloc[0]
                else 0,
                "max_impressions": int(result["max_impressions"].iloc[0])
                if result["max_impressions"].iloc[0]
                else 0,
            }

            print("Statistics for product_keyword_impressions:")
            if date_filter:
                print(f"  Date: {date_filter}")
            print(f"  Total records: {stats['total_records']:,}")
            print(f"  Unique products: {stats['unique_products']:,}")
            print(f"  Unique keywords: {stats['unique_keywords']:,}")
            print(f"  Total impressions: {stats['total_impressions']:,}")
            print(f"  Average impressions: {stats['avg_impressions']:.2f}")
            print(f"  Min impressions: {stats['min_impressions']:,}")
            print(f"  Max impressions: {stats['max_impressions']:,}")

            return stats
        except Exception as e:
            print(f"Error getting stats: {e}")
            return {}

    def close(self):
        """Close database connection."""
        if self.engine:
            self.engine.dispose()
            print("Database connection closed.")


# Convenience functions for direct usage
def fetch_product_keyword_impressions_batch(**kwargs) -> str:
    """Convenience function to fetch a single batch."""
    fetcher = ProductKeywordImpressionsBatchFetcher()
    try:
        return fetcher.fetch_batch(**kwargs)
    finally:
        fetcher.close()


def fetch_all_product_keyword_impressions(**kwargs) -> list[str]:
    """Convenience function to fetch all data in batches."""
    fetcher = ProductKeywordImpressionsBatchFetcher()
    try:
        return fetcher.fetch_all(**kwargs)
    finally:
        fetcher.close()


def get_product_keyword_impressions_count(**kwargs) -> int:
    """Convenience function to get record count."""
    fetcher = ProductKeywordImpressionsBatchFetcher()
    try:
        return fetcher.get_count(**kwargs)
    finally:
        fetcher.close()


def get_product_keyword_impressions_stats(**kwargs) -> dict:
    """Convenience function to get statistics."""
    fetcher = ProductKeywordImpressionsBatchFetcher()
    try:
        return fetcher.get_stats(**kwargs)
    finally:
        fetcher.close()
