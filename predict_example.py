#!/usr/bin/env python
"""
Example script showing how to use the LTR prediction pipeline.
"""

import pandas as pd
from predict_pipeline import LTRPredictor

def main():
    # Path to your model artifacts
    model_artifacts_dir = "/Users/mjaliz/basalam/learning-to-rank/model_artifacts"

    # Initialize the predictor
    predictor = LTRPredictor(
        model_path=f"{model_artifacts_dir}/model.json",
        scaler_path=f"{model_artifacts_dir}/scaler.pkl",
        vectorizer_path=f"{model_artifacts_dir}/vectorizer.pkl"
    )

    # Example 1: Predict from a CSV file
    print("Example 1: Predicting from CSV file")
    print("-" * 40)

    # Load sample data
    input_file = "/Users/mjaliz/basalam/learning-to-rank/training_data_filtered.csv"
    df_sample = pd.read_csv(input_file).head(1000)  # Use first 1000 rows as example

    # Get predictions
    results = predictor.predict_rankings(df_sample)

    # Show top results for first 3 queries
    for qid in results['qid'].unique()[:3]:
        query_results = results[results['qid'] == qid].head(5)
        print(f"\nQuery ID: {qid}")
        print(query_results[['product_id', 'rank', 'score']].to_string(index=False))

    # Save results
    output_file = "/Users/mjaliz/basalam/learning-to-rank/predictions_example.csv"
    results.to_csv(output_file, index=False)
    print(f"\nPredictions saved to {output_file}")

    # Example 2: Predict for new data
    print("\n\nExample 2: Predicting for new data")
    print("-" * 40)

    # Create sample new data
    new_data = pd.DataFrame({
        'qid': [999, 999, 999, 999, 999],
        'product_id': [1, 2, 3, 4, 5],
        'preparation_day': [2, 1, 3, 2, 4],
        'price': [1000000, 2000000, 1500000, 3000000, 2500000],
        'rating': [4.5, 4.8, 3.9, 5.0, 4.2],
        'sales_count': [100, 200, 50, 300, 150],
        'inventory': [10, 5, 20, 3, 8],
        'title': [
            'محصول اول با کیفیت عالی',
            'محصول دوم پرفروش',
            'محصول سوم اقتصادی',
            'محصول چهارم لوکس',
            'محصول پنجم محبوب'
        ]
    })

    # Get rankings
    new_results = predictor.predict_rankings(new_data)

    print(f"\nRankings for Query ID 999:")
    print(new_results[['product_id', 'rank', 'score', 'title']].to_string(index=False))

if __name__ == "__main__":
    main()