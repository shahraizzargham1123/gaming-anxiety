# Gaming Anxiety Prediction

A machine learning project to predict gaming-related anxiety levels based on gaming habits, demographics, and psychological factors.

## Project Goal

Predict the **Generalized Anxiety Disorder (GAD-7)** score of gamers using features related to their gaming behavior and personal characteristics. Understanding what factors contribute to gaming anxiety can help in developing healthier gaming habits and interventions.

## Dataset

The project uses the [Online Gaming Anxiety Dataset](https://www.kaggle.com/datasets/divyansh22/online-gaming-anxiety-data) containing survey responses from 13,000+ gamers.

### Features Used

| Feature | Description |
|---------|-------------|
| `Hours` | Weekly gaming hours |
| `Platform` | Gaming platform (PC, Console, Mobile, etc.) |
| `Playstyle` | Gaming style (Singleplayer, Multiplayer, etc.) |
| `whyplay` | Primary motivation for gaming |
| `streams` | Hours spent watching gaming streams |
| `earnings` | Whether gaming is a source of income |
| `Narcissism` | Self-reported narcissism score |
| `Age` | Player age |
| `Gender` | Player gender |
| `Work` | Employment status |
| `Residence_ISO3` | Country of residence |
| `SPIN_T` | Social Phobia Inventory score |
| `SWL_T` | Satisfaction with Life score |

### Target Variable

- `GAD_T`: Generalized Anxiety Disorder score (0-21 scale)

## Methodology

### 1. Data Preprocessing
- Filtered columns with minimal missing values
- Dropped rows with null values (12,565 samples retained)
- Encoded categorical variables using `OrdinalEncoder`
- Scaled features using `StandardScaler`
- 80/20 train-test split

### 2. Models Implemented

| Model | Description |
|-------|-------------|
| **PyTorch Neural Network** | 3-layer network (64→32→1) with ReLU, BatchNorm, and Dropout |
| **Linear Regression** | Sklearn baseline model |
| **Random Forest** | 500 trees, max_depth=30 |
| **XGBoost** | Gradient boosting with early stopping |
| **LightGBM** | Light gradient boosting machine |

## Results

| Model | Train R² | Test R² | Train MSE | Test MSE |
|-------|----------|---------|-----------|----------|
| PyTorch Neural Net | 0.389 | 0.304 | 13.44 | 15.22 |
| Linear Regression | 0.290 | 0.302 | 15.61 | 15.27 |
| Random Forest | 0.391 | 0.308 | 13.39 | 15.14 |
| **XGBoost** | **0.333** | **0.318** | **14.67** | **14.92** |
| LightGBM | 0.339 | 0.317 | 14.54 | 14.94 |

**Best Model**: XGBoost with the highest test R² (0.318) and lowest test MSE (14.92)

## Key Findings

- Gaming anxiety prediction is challenging with R² ~0.32, suggesting anxiety is influenced by many unmeasured factors
- Tree-based models (XGBoost, LightGBM) generalize better than neural networks on this dataset
- Social phobia (SPIN_T) and life satisfaction (SWL_T) are likely strong predictors of gaming anxiety

## Tech Stack

- **Data Processing**: pandas, numpy
- **Machine Learning**: scikit-learn, XGBoost, LightGBM
- **Deep Learning**: PyTorch
- **Visualization**: matplotlib

## Usage

```bash
# Clone the repository
git clone https://github.com/M-Subhan1/gaming-anxiety.git
cd gaming-anxiety

# Install dependencies
pip install pandas numpy scikit-learn torch xgboost lightgbm matplotlib

# Run the notebook
jupyter notebook gaming-anxiety.ipynb
```

## Project Structure

```
gaming-anxiety/
├── gaming-anxiety.ipynb    # Main analysis notebook
├── GamingStudy_data.csv    # Dataset (download from Kaggle)
└── README.md               # Project documentation
```

## License

MIT
