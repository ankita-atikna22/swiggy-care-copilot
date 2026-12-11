# Data Audit Report

## 1. Dataset Overview

| Metric         |   Value |
|:---------------|--------:|
| Total rows     |    4080 |
| Total columns  |      21 |
| Duplicate rows |      80 |

## 2. Data Types and Missing Values

|                      | Data Type   |   Missing Values |
|:---------------------|:------------|-----------------:|
| order_id             | str         |                0 |
| customer_id          | str         |                0 |
| order_date           | str         |                0 |
| order_hour           | int64       |                0 |
| city                 | str         |                0 |
| city_tier            | str         |                0 |
| cuisine_category     | str         |                0 |
| membership_level     | str         |                0 |
| payment_mode         | str         |                0 |
| weather              | str         |                0 |
| items_count          | int64       |                0 |
| order_value_inr      | int64       |                0 |
| delivery_distance_km | float64     |                0 |
| promised_eta_min     | int64       |                0 |
| actual_delivery_min  | int64       |                0 |
| restaurant_rating    | float64     |              169 |
| customer_age         | float64     |              195 |
| customer_tenure_days | int64       |                0 |
| orders_last_90d      | int64       |                0 |
| avg_order_value_inr  | int64       |                0 |
| refund_requested     | int64       |                0 |

## 3. Summary Statistics

|       |   order_hour |   items_count |   order_value_inr |   delivery_distance_km |   promised_eta_min |   actual_delivery_min |   restaurant_rating |   customer_age |   customer_tenure_days |   orders_last_90d |   avg_order_value_inr |   refund_requested |
|:------|-------------:|--------------:|------------------:|-----------------------:|-------------------:|----------------------:|--------------------:|---------------:|-----------------------:|------------------:|----------------------:|-------------------:|
| count |   4080       |    4080       |          4080     |             4080       |         4080       |             4080      |         3911        |      3885      |               4080     |        4080       |              4080     |        4080        |
| mean  |     17.2833  |       3.58922 |           397.344 |                4.13203 |           36.5123  |               50.9583 |            4.08405  |        40.7977 |                557.574 |          10.913   |               370.72  |           0.106863 |
| std   |      3.78039 |       1.58362 |           370.4   |                2.36874 |            9.91718 |               18.8397 |            0.491884 |        13.8887 |                293.422 |           5.77506 |               184.174 |           0.308977 |
| min   |     10       |       1       |            95     |                0.4     |           15       |               13      |            2.5      |        18      |                  3     |           1       |               156     |           0        |
| 25%   |     14       |       2       |           244.75  |                2.4     |           29       |               39      |            3.7      |        28      |                417.75  |           5       |               262     |           0        |
| 50%   |     18       |       3       |           312     |                3.7     |           35       |               49      |            4.1      |        41      |                588     |          13       |               298.5   |           0        |
| 75%   |     20       |       5       |           430     |                5.4     |           42       |               59      |            4.4      |        53      |                755     |          15       |               355     |           0        |
| max   |     23       |       9       |          8874     |               14       |           80       |              290      |            5        |        65      |               1309     |          22       |               963     |           1        |

## 4. Data Cleaning Results

| Metric                     |   Value |
|:---------------------------|--------:|
| Original rows              | 4080    |
| Duplicate rows removed     |   80    |
| Restaurant ratings imputed |  165    |
| Customer ages imputed      |  189    |
| Restaurant rating median   |    4.1  |
| Customer age median        |   41    |
| High-value orders flagged  |  410    |
| High-value orders (%)      |   10.25 |
| Final rows                 | 4000    |
| Final columns              |   22    |
| Remaining missing values   |    0    |
| Duplicate order IDs        |    0    |

## 5. Cleaning Justifications

- Exact duplicate rows were removed while retaining the first occurrence.
- Order dates were converted to datetime using the explicit DD-MM-YYYY format.
- Restaurant rating was imputed using the median because it is robust to extreme ratings and provides a representative value.
- Customer age was imputed using the median because it is robust to extreme values and preserves a whole-year age value in this dataset.
- Order value outliers were flagged using the 1.5 x IQR rule rather than deleted because expensive orders may represent legitimate customer purchases.
- Removing these outliers would discard useful business information and reduce the representativeness of the dataset.
- Imputation statistics and IQR fences were calculated on the complete deduplicated dataset as part of the required data preparation. This is a limitation for subsequent model evaluation.


## 6. Feature Engineering Results

| Metric                 |   Value |
|:-----------------------|--------:|
| Total rows             | 4000    |
| Total columns          |   44    |
| Missing values         |    0    |
| Duplicate column names |    0    |
| Weekend orders         | 1146    |
| Weekend orders (%)     |   28.65 |

### Distance Binning

| distance_band   |   Total Orders |
|:----------------|---------------:|
| Medium          |           1725 |
| Short           |           1525 |
| Long            |            654 |
| Very Long       |             96 |

Bin edges in km: 0, 3, 6, 10, infinity.
Intervals: [0, 3], (3, 6], (6, 10], (10, infinity).
These bands provide interpretable delivery distance categories.


### Ordinal Encoding

| membership_level   |   membership_level_code |
|:-------------------|------------------------:|
| Basic              |                       0 |
| Silver             |                       1 |
| Gold               |                       2 |

Alphabetical encoding would incorrectly rank Silver above Gold. The explicit mapping preserves the business hierarchy Basic < Silver < Gold.


### Derived Feature Correlations

|                     |   Correlation |
|:--------------------|--------------:|
| actual_delivery_min |     0.332252  |
| delay_min           |     0.385903  |
| delay_ratio         |     0.359182  |
| value_per_item      |    -0.0157753 |

### One-Hot Encoding

City tier, cuisine category, payment mode and weather are nominal variables without a natural hierarchy. Fixed categories ensure consistent feature columns during training and single-order prediction.


### Scaling and Data Leakage

Scaling is deferred until Part B so that the modelling scaler is fitted only on training data. This prevents test-set statistics from influencing the scaling process.
Cleaning and customer segmentation statistics are computed on all rows by assignment design, which is a known simplification.


### Prediction Timing Limitation

Delivery delay features require actual delivery time, so the model is intended for risk assessment when that information is available.
