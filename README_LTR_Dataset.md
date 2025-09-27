# Learning to Rank Dataset Preparation

This project provides tools to create learning-to-rank (LTR) datasets from clicks and impressions data for training XGBoost ranking models.

## Overview

The solution transforms your clicks and impressions data into the standard learning-to-rank format:

```
qid    label    keyword         features...
1      1        "search term"   feature1, feature2, ...
1      0        "search term"   feature1, feature2, ...
2      1        "other term"    feature1, feature2, ...
2      0        "other term"    feature1, feature2, ...
```

Where:
- **qid**: Query ID (grouped by keyword)
- **label**: 1 for clicked products, 0 for impression-only products  
- **keyword**: The search keyword/query (for reference and analysis)
- **features**: Numeric features like impression_count, click_count, avg_position_clicked, etc.

## Data Structure

Your data should be organized as:
```
data/
├── clicks/
│   ├── batch_0000_offset_0_limit_100000.csv
│   ├── batch_0001_offset_100000_limit_100000.csv
│   └── ...
└── impressions/
    ├── batch_0000_offset_0_limit_100000.csv
    ├── batch_0001_offset_100000_limit_100000.csv
    └── ...
```

### Expected CSV Format

**Clicks CSV columns:**
- `date_`: Date of the click
- `product_id`: Product identifier
- `keyword`: Search keyword
- `click_count`: Number of clicks
- `avg_position_clicked`: Average position where clicks occurred

**Impressions CSV columns:**
- `date_`: Date of the impression
- `product_id`: Product identifier  
- `keyword`: Search keyword
- `impression_count`: Number of impressions

## Usage

### Option 1: Command Line Interface

```bash
# Basic usage with default settings
uv run python create_ltr_dataset_cli.py

# Custom output file and limit negative samples
uv run python create_ltr_dataset_cli.py --output my_dataset.csv --max-negatives 500

# Output in LibSVM format for XGBoost
uv run python create_ltr_dataset_cli.py --format libsvm --output dataset.libsvm

# Custom data directory
uv run python create_ltr_dataset_cli.py --data-dir /path/to/your/data

# Verbose logging
uv run python create_ltr_dataset_cli.py --verbose
```

### Option 2: Python API

```python
from src.ltr_dataset_preparation import LTRDatasetPreparator, create_ltr_dataset_simple

# Simple usage
dataset_path = create_ltr_dataset_simple(
    data_dir="data",
    output_path="hoosha_ltr_dataset.csv",
    max_negatives_per_query=1000
)

# Advanced usage
preparator = LTRDatasetPreparator("data")
dataset_df = preparator.create_ltr_dataset(
    max_negatives_per_query=500,
    min_impressions_for_negative=2
)
xgb_df = preparator.prepare_xgboost_format(dataset_df)
preparator.save_dataset(xgb_df, "output.csv", "csv")
```

### Option 3: Jupyter Notebook

Use the provided notebook at `notebooks/prepare_data.ipynb` for interactive exploration and dataset creation.

## Features

### Label Creation Logic
- **Positive samples (label=1)**: All keyword-product pairs from clicks data
- **Negative samples (label=0)**: Keyword-product pairs from impressions data that do NOT appear in clicks data

### Query Grouping
- Each unique keyword becomes a query (qid)
- All products for the same keyword are ranked against each other
- Perfect for learning-to-rank scenarios where you want to rank products for search queries

### Keyword Preservation
- The keyword column is preserved in the final dataset for reference and analysis
- Useful for debugging, analysis, and understanding model performance per query
- In LibSVM format, keywords are excluded from features but preserved in CSV format

### Flexible Sampling
- Control the ratio of negative to positive samples per query
- Filter by minimum impression counts
- Handle large datasets efficiently with batch processing

### Output Formats
- **CSV**: Easy to read and analyze, includes keyword column
- **LibSVM**: Direct input for XGBoost learning-to-rank models (keywords excluded from features)

## Example Output

```csv
qid,label,keyword,product_id,impression_count,click_count,avg_position_clicked
1,1,"کفش ورزشی",12345,50,5,2.4
1,0,"کفش ورزشی",67890,30,0,
1,0,"کفش ورزشی",11111,25,0,
2,1,"تلفن همراه",22222,100,10,1.8
2,0,"تلفن همراه",33333,75,0,
```

## Configuration Options

| Parameter | Description | Default |
|-----------|-------------|---------|
| `data_dir` | Path to data directory | `data/` |
| `output` | Output file path | `hoosha_ltr_dataset.csv` |
| `format` | Output format (csv/libsvm) | `csv` |
| `max_negatives` | Max negative samples per query | No limit |
| `min_impressions` | Min impressions for negatives | 1 |

## Performance Tips

1. **Memory Management**: For large datasets, use `max_negatives_per_query` to limit memory usage
2. **Balanced Dataset**: Aim for 10-100 negative samples per positive sample for good model performance
3. **Quality Filtering**: Use `min_impressions_for_negative` to filter low-quality impressions

## Next Steps for XGBoost Training

After creating your dataset, you can train an XGBoost learning-to-rank model:

```python
import xgboost as xgb
import pandas as pd

# Load the dataset
df = pd.read_csv('hoosha_ltr_dataset.csv')

# Prepare features and labels (exclude qid, label, keyword from features)
feature_columns = [col for col in df.columns if col not in ['qid', 'label', 'keyword']]
features = df[feature_columns]
labels = df['label']
qids = df['qid']

# Create DMatrix for learning-to-rank
dtrain = xgb.DMatrix(features, label=labels)
dtrain.set_group([len(df[df['qid'] == qid]) for qid in df['qid'].unique()])

# Train the model
params = {
    'objective': 'rank:pairwise',
    'eval_metric': 'ndcg',
    'eta': 0.1,
    'max_depth': 6
}

model = xgb.train(params, dtrain, num_boost_round=100)
```

## Troubleshooting

### Common Issues

1. **No CSV files found**: Ensure your data directory structure matches the expected format
2. **Memory errors**: Use `max_negatives_per_query` to limit dataset size
3. **No positive samples**: Check that your clicks data contains valid records
4. **Module not found**: Use `uv run python` instead of `python` directly

### Getting Help

- Check the verbose output: `--verbose` flag provides detailed logging
- Examine the notebook for step-by-step examples
- Review the sample data outputs to understand the format

## Dependencies

- pandas >= 2.3.2
- pathlib (built-in)
- logging (built-in)

Install with: `uv sync` or `pip install pandas`
