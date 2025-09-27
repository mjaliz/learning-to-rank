# LTR Prediction Pipeline

## Overview
The prediction pipeline provides a clean interface for making ranking predictions using your trained XGBoost LTR model.

## Files
- `predict_pipeline.py`: Main prediction pipeline class and utilities
- `predict_example.py`: Example usage script
- `model_artifacts/`: Directory containing saved model and preprocessors

## Installation
Ensure you have the required dependencies:
```bash
pip install xgboost pandas numpy scikit-learn scipy
```

## Usage

### Command Line
```bash
# Basic prediction
python predict_pipeline.py \
    --input data.csv \
    --output predictions.csv \
    --model model_artifacts/model.json \
    --scaler model_artifacts/scaler.pkl \
    --vectorizer model_artifacts/vectorizer.pkl

# Show only top 10 results per query
python predict_pipeline.py \
    --input data.csv \
    --model model_artifacts/model.json \
    --top-k 10
```

### Python API
```python
from predict_pipeline import LTRPredictor

# Initialize predictor
predictor = LTRPredictor(
    model_path="model_artifacts/model.json",
    scaler_path="model_artifacts/scaler.pkl",
    vectorizer_path="model_artifacts/vectorizer.pkl"
)

# Predict from DataFrame
results = predictor.predict_rankings(df)

# Predict from file
results = predictor.predict_from_file("input.csv", "output.csv")
```

### In Jupyter Notebook
First, save your trained model artifacts:
```python
import pickle
from pathlib import Path

# Create output directory
output_dir = Path("model_artifacts")
output_dir.mkdir(exist_ok=True)

# Save model
ranker.save_model(output_dir / "model.json")

# Save scaler
with open(output_dir / "scaler.pkl", 'wb') as f:
    pickle.dump(scaler, f)

# Save vectorizer
with open(output_dir / "vectorizer.pkl", 'wb') as f:
    pickle.dump(vectorizer, f)
```

Then use the predictor:
```python
from predict_pipeline import LTRPredictor

predictor = LTRPredictor(
    model_path="model_artifacts/model.json",
    scaler_path="model_artifacts/scaler.pkl",
    vectorizer_path="model_artifacts/vectorizer.pkl"
)

results = predictor.predict_rankings(test_data)
```

## Input Data Format
The input CSV should contain:
- `qid`: Query ID (required)
- `product_id`: Product identifier (required)
- Feature columns: `preparation_day`, `price`, `rating`, `sales_count`, `inventory`
- `title`: Product title (optional, used if vectorizer provided)

## Output Format
The output includes all input columns plus:
- `score`: Ranking score from the model
- `rank`: Rank within each query (1 = best)

Results are sorted by query ID and rank.

## Model Artifacts
After training, save these artifacts:
1. `model.json`: XGBoost model file
2. `scaler.pkl`: MinMaxScaler for numeric features
3. `vectorizer.pkl`: TfidfVectorizer for text features

## Example Workflow

1. **Train model** (in notebook):
```python
# Train your model
ranker.fit(X_train, y_train, qid=qid_train)

# Save artifacts
save_model_artifacts(ranker, scaler, vectorizer, "model_artifacts")
```

2. **Prepare new data**:
```csv
qid,product_id,preparation_day,price,rating,sales_count,inventory,title
1,101,2,1000000,4.5,100,10,محصول عالی
1,102,1,2000000,4.8,200,5,محصول پرفروش
```

3. **Make predictions**:
```bash
python predict_pipeline.py -i new_data.csv -o rankings.csv -m model_artifacts/model.json
```

4. **Analyze results**:
```python
import pandas as pd
results = pd.read_csv("rankings.csv")

# Top products for each query
for qid in results['qid'].unique():
    top_products = results[results['qid'] == qid].head(5)
    print(f"Query {qid}: Top products - {top_products['product_id'].tolist()}")
```

## Notes
- The pipeline automatically handles missing values
- Text features are optional (if no vectorizer provided, uses numeric features only)
- Scaling is optional (if no scaler provided, uses raw features)
- Rankings are query-specific (products are ranked within their query group)