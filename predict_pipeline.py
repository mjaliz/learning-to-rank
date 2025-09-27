import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack
import pickle
import argparse
from pathlib import Path


class LTRPredictor:
    def __init__(self, model_path, scaler_path=None, vectorizer_path=None):
        """
        Initialize the LTR prediction pipeline.

        Args:
            model_path: Path to the trained XGBoost model
            scaler_path: Path to the fitted MinMaxScaler (optional)
            vectorizer_path: Path to the fitted TfidfVectorizer (optional)
        """
        self.model = xgb.XGBRanker()
        self.model.load_model(model_path)

        self.scaler = None
        if scaler_path and Path(scaler_path).exists():
            with open(scaler_path, 'rb') as f:
                self.scaler = pickle.load(f)

        self.vectorizer = None
        if vectorizer_path and Path(vectorizer_path).exists():
            with open(vectorizer_path, 'rb') as f:
                self.vectorizer = pickle.load(f)

    def preprocess_features(self, df):
        """
        Preprocess features for prediction.

        Args:
            df: DataFrame with raw features

        Returns:
            Preprocessed feature matrix
        """
        # Fill missing titles
        df["title"] = df["title"].fillna("")

        # Select numeric features (excluding identifiers and labels)
        numeric_features = [
            "preparation_day", "price", "rating",
            "sales_count", "inventory"
        ]

        # Check which features are available
        available_features = [f for f in numeric_features if f in df.columns]
        X = df[available_features].copy()

        # Handle missing values
        X = X.fillna(0)

        # Scale features if scaler is available
        if self.scaler:
            X_scaled = self.scaler.transform(X)
        else:
            X_scaled = X.values

        # Add text features if vectorizer is available
        if self.vectorizer and "title" in df.columns:
            X_text = self.vectorizer.transform(df["title"])
            X_final = hstack([X_scaled, X_text])
        else:
            X_final = X_scaled

        return X_final

    def predict_rankings(self, df, qid_column="qid", product_id_column="product_id"):
        """
        Predict rankings for products within each query.

        Args:
            df: DataFrame with features and query IDs
            qid_column: Name of the query ID column
            product_id_column: Name of the product ID column

        Returns:
            DataFrame with rankings
        """
        # Preprocess features
        X = self.preprocess_features(df)

        # Get predictions
        scores = self.model.predict(X)

        # Add scores to dataframe
        df_results = df.copy()
        df_results["score"] = scores

        # Rank within each query group
        df_results["rank"] = df_results.groupby(qid_column)["score"].rank(
            ascending=False, method="min"
        ).astype(int)

        # Sort by query and rank
        df_results = df_results.sort_values([qid_column, "rank"])

        return df_results

    def predict_from_file(self, input_path, output_path=None):
        """
        Predict rankings from a CSV file.

        Args:
            input_path: Path to input CSV file
            output_path: Path to save results (optional)

        Returns:
            DataFrame with predictions
        """
        # Load data
        df = pd.read_csv(input_path)

        # Get predictions
        df_results = self.predict_rankings(df)

        # Save if output path provided
        if output_path:
            df_results.to_csv(output_path, index=False)
            print(f"Results saved to {output_path}")

        return df_results


def save_model_artifacts(model, scaler, vectorizer, output_dir):
    """
    Save model and preprocessing artifacts for later use.

    Args:
        model: Trained XGBoost model
        scaler: Fitted MinMaxScaler
        vectorizer: Fitted TfidfVectorizer
        output_dir: Directory to save artifacts
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    # Save model
    model.save_model(output_dir / "model.json")

    # Save scaler
    if scaler:
        with open(output_dir / "scaler.pkl", 'wb') as f:
            pickle.dump(scaler, f)

    # Save vectorizer
    if vectorizer:
        with open(output_dir / "vectorizer.pkl", 'wb') as f:
            pickle.dump(vectorizer, f)

    print(f"Model artifacts saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="LTR Prediction Pipeline")
    parser.add_argument("--input", "-i", required=True, help="Path to input CSV file")
    parser.add_argument("--output", "-o", help="Path to output CSV file")
    parser.add_argument("--model", "-m", required=True, help="Path to trained model")
    parser.add_argument("--scaler", "-s", help="Path to scaler pickle file")
    parser.add_argument("--vectorizer", "-v", help="Path to vectorizer pickle file")
    parser.add_argument("--top-k", "-k", type=int, default=20,
                       help="Number of top results to show per query")

    args = parser.parse_args()

    # Initialize predictor
    predictor = LTRPredictor(
        model_path=args.model,
        scaler_path=args.scaler,
        vectorizer_path=args.vectorizer
    )

    # Make predictions
    results = predictor.predict_from_file(args.input, args.output)

    # Show sample results
    print("\nSample predictions (first 3 queries):")
    for qid in results["qid"].unique()[:3]:
        query_results = results[results["qid"] == qid].head(args.top_k)
        print(f"\nQuery ID: {qid}")
        print(query_results[["product_id", "rank", "score"]].to_string(index=False))


if __name__ == "__main__":
    main()