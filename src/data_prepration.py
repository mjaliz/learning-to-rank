import asyncio
import os
from pathlib import Path
from typing import Optional
from urllib.parse import quote_plus

import pandas as pd
from elasticsearch import Elasticsearch
from sqlalchemy import create_engine

from src.confg import settings

DATA_DIR = Path("/Users/mjaliz/basalam/learning-to-rank/data")

# # اطلاعات اتصال به PostgreSQL
# db_host = settings.POSTGRES_HOST
# db_name = settings.POSTGRES_DB
# db_user = settings.POSTGRES_USER
# db_password = settings.POSTGRES_PASSWORD
# db_port = settings.POSTGRES_PORT

# اطلاعات اتصال به Elasticsearch
es_host = settings.ELASTIC_HOST
es_port = settings.ELASTIC_PORT
es_index = settings.ELASTIC_INDEX

# # کوئری‌های SQL
# query_positive = """
# SELECT
#     pki.keyword,
#     pki.date_,
#     pkc.product_id,
#     1 AS label,
#     pki.impression_count,
#     pkc.click_count,
#     pkc.avg_position_clicked
# FROM
#     search_worker.product_keyword_impressions pki
# JOIN
#     search_worker.product_keyword_clicks pkc ON pki.keyword = pkc.keyword AND pki.date_ = pkc.date_
# WHERE
#     pkc.click_count > 0
# LIMIT 100;
# """

# # Option 1: Using LEFT JOIN with NULL check (most efficient)
# query_negative_optimized_v1 = """
# SELECT
#     pki.keyword,
#     pki.date_,
#     pki.product_id,
#     0 AS label,
#     pki.impression_count,
#     0 AS click_count,
#     NULL AS avg_position_clicked
# FROM
#     search_worker.product_keyword_impressions pki
# LEFT JOIN
#     search_worker.product_keyword_clicks pkc ON pki.product_id = pkc.product_id
# WHERE
#     pkc.product_id IS NULL
#     AND pki.impression_count > 0
# LIMIT 100;
# """

# # Option 2: Using NOT EXISTS (often faster than NOT IN)
# query_negative_optimized_v2 = """
# SELECT
#     pki.keyword,
#     pki.date_,
#     pki.product_id,
#     0 AS label,
#     pki.impression_count,
#     0 AS click_count,
#     NULL AS avg_position_clicked
# FROM
#     search_worker.product_keyword_impressions pki
# WHERE
#     NOT EXISTS (
#         SELECT 1
#         FROM search_worker.product_keyword_clicks pkc
#         WHERE pkc.product_id = pki.product_id
#     )
#     AND pki.impression_count > 0
# LIMIT 100;
# """

# # Option 3: Using EXCEPT (PostgreSQL specific, very efficient)
# query_negative_optimized_v3 = """
# SELECT
#     pki.keyword,
#     pki.date_,
#     pki.product_id,
#     0 AS label,
#     pki.impression_count,
#     0 AS click_count,
#     NULL AS avg_position_clicked
# FROM
#     search_worker.product_keyword_impressions pki
# WHERE
#     pki.product_id IN (
#         SELECT product_id FROM search_worker.product_keyword_impressions
#         EXCEPT
#         SELECT product_id FROM search_worker.product_keyword_clicks
#     )
#     AND pki.impression_count > 0
# LIMIT 100;
# """

# # Original query (kept for reference)
# query_negative_original = """
# SELECT
#     pki.keyword,
#     pki.date_,
#     pki.product_id,
#     0 AS label,
#     pki.impression_count,
#     0 AS click_count,
#     NULL AS avg_position_clicked
# FROM
#     search_worker.product_keyword_impressions pki
# WHERE
#     pki.product_id NOT IN (SELECT product_id FROM search_worker.product_keyword_clicks)
#     AND pki.impression_count > 0
# LIMIT 100;
# """

# # Use the most efficient version by default
# query_negative = query_negative_optimized_v1

# # Database Index Recommendations for optimal performance:
# # 1. CREATE INDEX idx_product_keyword_impressions_product_id ON search_worker.product_keyword_impressions(product_id);
# # 2. CREATE INDEX idx_product_keyword_impressions_impression_count ON search_worker.product_keyword_impressions(impression_count) WHERE impression_count > 0;
# # 3. CREATE INDEX idx_product_keyword_clicks_product_id ON search_worker.product_keyword_clicks(product_id);
# # 4. CREATE INDEX idx_product_keyword_clicks_compound ON search_worker.product_keyword_clicks(keyword, date_, product_id);
# # 5. CREATE INDEX idx_product_keyword_impressions_compound ON search_worker.product_keyword_impressions(keyword, date_, product_id);

# # اتصال به PostgreSQL با SQLAlchemy
# # URL encode credentials to handle special characters
# encoded_user = quote_plus(db_user)
# encoded_password = quote_plus(db_password)
# database_url = (
#     f"postgresql://{encoded_user}:{encoded_password}@{db_host}:{db_port}/{db_name}"
# )
# engine = create_engine(database_url)

# # استخراج داده‌ها
# positive_df = pd.read_sql_query(query_positive, engine)
# negative_df = pd.read_sql_query(query_negative, engine)

# ترکیب داده‌ها
# training_df = pd.concat([positive_df, negative_df], ignore_index=True)
# training_df = training_df.sample(frac=0.001, random_state=42)

# اتصال به Elasticsearch
es = Elasticsearch(
    hosts=["https://prod-search-elastic.bk0.basalam.dev:443"],
    timeout=30,
)


async def get_product_info_async(product_ids: list[int], semaphore: asyncio.Semaphore):
    async with semaphore:
        print(f"Getting product info for {len(product_ids)} products")
        return await asyncio.to_thread(get_product_info, product_ids)


# تابع برای استخراج اطلاعات محصول از Elasticsearch
def get_product_info(product_ids: list[int]):
    try:
        doc = es.search(
            index=es_index,
            body={
                "query": {"terms": {"id": product_ids}},
                "size": len(product_ids),  # Set limit to number of product IDs
                "_source": [
                    "id",
                    "title",
                    "price",
                    "rating",
                    "sales_count",
                    "inventory",
                    "new_category.id",
                    "vendor.vendor_score",
                    "is_free_shipping",
                    "preparation_day",
                ],
            },
        )
        hits = doc["hits"]["hits"]
        return hits
    except Exception as e:
        print(f"Error getting product info: {e}")
        return []


def fetch_product_keyword_clicks_batch(
    limit: int = 10000,
    offset: int = 0,
    output_dir: str = "data_batches",
    batch_name: Optional[str] = None,
    date_filter: Optional[str] = None,
) -> str:
    """
    Fetch data from product_keyword_clicks table with pagination and save to CSV.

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
        click_count,
        avg_position_clicked
    FROM search_worker.product_keyword_clicks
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
        df = pd.read_sql_query(query, engine)

        # Generate filename
        if batch_name:
            filename = f"{batch_name}_offset_{offset}_limit_{limit}.csv"
        else:
            date_suffix = f"_date_{date_filter}" if date_filter else ""
            filename = f"product_keyword_clicks_batch{date_suffix}_offset_{offset}_limit_{limit}.csv"

        filepath = os.path.join(output_dir, filename)

        # Save to CSV
        df.to_csv(filepath, index=False)

        print(f"Batch saved: {filepath} ({len(df)} records)")
        return filepath

    except Exception as e:
        print(f"Error fetching batch (offset={offset}, limit={limit}): {e}")
        raise


def fetch_all_product_keyword_clicks(
    batch_size: int = 10000,
    output_dir: str = "data_batches",
    date_filter: Optional[str] = None,
    max_batches: Optional[int] = None,
) -> list[str]:
    """
    Fetch all data from product_keyword_clicks table in batches.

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
            filepath = fetch_product_keyword_clicks_batch(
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


def get_product_keyword_clicks_count(date_filter: Optional[str] = None) -> int:
    """
    Get total count of records in product_keyword_clicks table.

    Args:
        date_filter: Date filter in format 'YYYY-MM-DD' (optional)

    Returns:
        Total number of records
    """
    base_query = "SELECT COUNT(*) as total FROM search_worker.product_keyword_clicks"

    if date_filter:
        query = f"{base_query} WHERE date_ = '{date_filter}'"
    else:
        query = base_query

    try:
        result = pd.read_sql_query(query, engine)
        total_count = result["total"].iloc[0]
        print(f"Total records in product_keyword_clicks: {total_count:,}")
        if date_filter:
            print(f"For date {date_filter}: {total_count:,} records")
        return total_count
    except Exception as e:
        print(f"Error getting count: {e}")
        return 0


# Example usage functions
def example_fetch_single_batch():
    """Example: Fetch a single batch of 1000 records"""
    print("=== Example: Fetching single batch ===")
    filepath = fetch_product_keyword_clicks_batch(
        limit=1000, offset=0, batch_name="example_batch"
    )

    # Show sample data
    df = pd.read_csv(filepath)
    print(f"Sample data from {filepath}:")
    print(df.head())
    print(f"Shape: {df.shape}")
    return filepath


def example_fetch_by_date():
    """Example: Fetch all data for a specific date"""
    print("=== Example: Fetching by date ===")
    # You can replace this with an actual date from your data
    sample_date = "2024-01-01"  # Replace with actual date

    # First check if data exists for this date
    count = get_product_keyword_clicks_count(date_filter=sample_date)
    if count == 0:
        print(f"No data found for date {sample_date}")
        return []

    # Fetch data for the date
    files = fetch_all_product_keyword_clicks(
        batch_size=5000,
        date_filter=sample_date,
        max_batches=2,  # Limit for example
    )
    return files


def prepare_data():
    # استخراج اطلاعات محصول برای هر محصول در training_df
    # use tqdm
    training_df = pd.read_csv(DATA_DIR / "train.csv")

    product_info_df = pd.read_csv(DATA_DIR / "product_info_processed.csv")

    # ادغام اطلاعات محصول با training_df
    training_df = pd.merge(training_df, product_info_df, on="product_id", how="left")

    # محاسبه ویژگی‌های ترکیبی
    training_df["price_rating_ratio"] = training_df["price"] / (
        training_df["rating"] + 1e-6
    )  # جلوگیری از تقسیم بر صفر
    training_df["sales_rating_ratio"] = training_df["sales_count"] / (
        training_df["rating"] + 1e-6
    )
    training_df["price_inventory_ratio"] = training_df["price"] / (
        training_df["inventory"] + 1e-6
    )

    # گروه‌بندی بر اساس keyword و اختصاص QID
    # ایجاد یک دیکشنری برای نگاشت keyword به QID
    unique_keywords = training_df["keyword"].unique()
    keyword_to_qid = {keyword: idx for idx, keyword in enumerate(unique_keywords)}

    # اضافه کردن ستون QID به DataFrame
    training_df["qid"] = training_df["keyword"].map(keyword_to_qid)

    # مرتب‌سازی بر اساس QID و سپس بر اساس label (برای بهتر کردن فرمت داده‌ها برای learning to rank)
    training_df = training_df.sort_values(["qid"], ascending=[True]).reset_index(
        drop=True
    )

    print(f"تعداد کلیدواژه‌های منحصر به فرد: {len(unique_keywords)}")

    # ذخیره داده‌ها در یک فایل CSV
    training_df.to_csv("training_data.csv", index=False)


async def get_product_info_from_es():
    training_df = pd.read_csv(DATA_DIR / "train.csv")
    semaphore = asyncio.Semaphore(value=5)
    product_ids = training_df["product_id"].unique().tolist()
    batch_size = 500
    tasks = [
        get_product_info_async(product_ids[i : i + batch_size], semaphore)
        for i in range(0, len(product_ids), batch_size)
    ]
    res = await asyncio.gather(*tasks)
    rows = [r["_source"] for rs in res for r in rs]
    pd.DataFrame.from_records(rows).to_csv("product_info.csv", index=False)


# بستن اتصال SQLAlchemy
# engine.dispose()
if __name__ == "__main__":
    # asyncio.run(get_product_info_from_es())
    prepare_data()
