# NYC Airbnb Price Prediction

A machine learning mini-project that predicts New York City Airbnb listing prices using **Linear Regression** on the [AB_NYC_2019](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data) dataset (~48,895 listings).

## Key Steps
- **EDA & Data Cleaning:** Handled missing values (`reviews_per_month` imputed with 0) and dropped irrelevant ID/text columns.
- **Outlier Treatment:** Filtered out extreme prices (above 95th percentile: $355) and long-term stays (above 30 minimum nights).
- **Feature Engineering:** Dropped high-cardinality `neighbourhood` column and applied One-Hot Encoding (`drop_first=True`) to `neighbourhood_group` and `room_type`.
- **Modeling:** Trained a Linear Regression model using an 80/20 train-test split (`random_state=42`).

## Model Performance
- **R² Score:** `0.4868`
- **Mean Absolute Error (MAE):** `$38.32`
- **Root Mean Squared Error (RMSE):** `$52.54`

## Tech Stack
Python • Pandas • NumPy • Matplotlib • Seaborn • Scikit-learn
```[cite: 1, 2, 3, 4]
