# Exploratory Data Analysis

Analysis of the raw synthetic orders dataset, including duplicates.

## 1. Five-Number Summary

|     |   order_value_inr |   delivery_distance_km |   actual_delivery_min |   restaurant_rating |
|:----|------------------:|-----------------------:|----------------------:|--------------------:|
| min |             95    |                    0.4 |                    13 |                 2.5 |
| 25% |            244.75 |                    2.4 |                    39 |                 3.7 |
| 50% |            312    |                    3.7 |                    49 |                 4.1 |
| 75% |            430    |                    5.4 |                    59 |                 4.4 |
| max |           8874    |                   14   |                   290 |                 5   |

## 2. Skewness Analysis

|                      |   Skewness |
|:---------------------|-----------:|
| order_value_inr      |  12.342    |
| delivery_distance_km |   1.05935  |
| actual_delivery_min  |   2.62939  |
| restaurant_rating    |  -0.138545 |

Order value is the most skewed variable because extremely expensive orders create a long right tail.

## 3. Outlier Analysis

| Column               |     Q1 |    Q3 |    IQR |   Lower Fence |   Upper Fence |   Outlier Count |
|:---------------------|-------:|------:|-------:|--------------:|--------------:|----------------:|
| order_value_inr      | 244.75 | 430   | 185.25 |       -33.125 |       707.875 |             421 |
| delivery_distance_km |   2.4  |   5.4 |   3    |        -2.1   |         9.9   |             106 |
| actual_delivery_min  |  39    |  59   |  20    |         9     |        89     |             108 |
| restaurant_rating    |   3.7  |   4.4 |   0.7  |         2.65  |         5.45  |              13 |

## 4. Correlation Analysis

|                      |   Correlation |
|:---------------------|--------------:|
| actual_delivery_min  |    0.334324   |
| restaurant_rating    |   -0.120365   |
| order_hour           |    0.0769163  |
| items_count          |    0.0511569  |
| orders_last_90d      |   -0.03367    |
| avg_order_value_inr  |    0.0333707  |
| delivery_distance_km |    0.0197072  |
| promised_eta_min     |    0.0170142  |
| customer_tenure_days |   -0.0153894  |
| customer_age         |   -0.00618309 |
| order_value_inr      |    0.00040502 |

## 5. Refund Rate Analysis


### Refund Rate by city_tier

| city_tier   |   Total Orders |   Refund Requests |   Refund Rate (%) |
|:------------|---------------:|------------------:|------------------:|
| Metro       |           3242 |               326 |           10.0555 |
| Tier-2      |            838 |               110 |           13.1265 |

### Refund Rate by payment_mode

| payment_mode     |   Total Orders |   Refund Requests |   Refund Rate (%) |
|:-----------------|---------------:|------------------:|------------------:|
| Card             |            758 |                83 |           10.9499 |
| Cash on Delivery |            696 |                84 |           12.069  |
| UPI              |           2208 |               221 |           10.0091 |
| Wallet           |            418 |                48 |           11.4833 |

### Refund Rate by weather

| weather   |   Total Orders |   Refund Requests |   Refund Rate (%) |
|:----------|---------------:|------------------:|------------------:|
| Clear     |           3299 |               323 |           9.79085 |
| Rain      |            781 |               113 |          14.4686  |

## 6. Key Business Findings

- Actual delivery time has the strongest observed linear association with refund requests.
- Higher restaurant ratings are associated with fewer refund requests.
- Tier-2 cities have a higher refund request rate than metro cities.
- Cash on Delivery has the highest refund request rate among payment modes.
- Rainy weather is associated with a higher refund request rate than clear weather.
- Correlation does not imply causation.
