# API and Inference Log

## Batch versus real-time inference

### Benchmark results

| Inference mode | Orders | Total time (ms) | Time per order (ms) |
|---|---:|---:|---:|
| Real-time | 100 | 447.250625 | 4.472506 |
| Batch | 4000 | 37.411541 | 0.009353 |

The batch implementation achieved approximately 478.2 times higher per-order processing speed in this benchmark.

### Inference consistency

- Single-order and batch probabilities were compared for 20 orders.
- Maximum absolute probability difference: 0.0.
- The in-memory comparison passed the 1e-9 tolerance requirement.
- The saved CSV comparison passed the 1e-6 tolerance requirement.
- All 4,000 orders were processed successfully.
- At threshold 0.2, 447 orders were flagged as risky (11.175%).

### Business use cases

Real-time inference is appropriate for live customer-support conversations where an immediate prediction is required.

Batch inference is appropriate for nightly proactive-care screening of thousands of orders.

Batch processing reduces repeated model-loading and feature-processing overhead through vectorised operations.

Risk flags should prioritise human review rather than automatically deny refunds.

### Benchmark limitations

The measurements were collected locally using Python's perf_counter. Single-order inference loads the model and customer mapping on each call, whereas batch inference loads them once. Batch timing includes CSV input and output. These measurements do not include HTTP request latency and may vary across machines and implementations.

## API endpoint request and response logs

## Part F: API Implementation and Testing

### API Environment

| Component | Version |
|---|---|
| Python | 3.11.9 |
| FastAPI | 0.168.3 |
| Uvicorn | 0.58.0 |
| Pydantic | 2.14.4 |
| HTTPX | 0.29.0 |
| API version | 1.0.0 |
| Refund risk model version | v2 |

Dependency verification completed successfully using `python -m pip check`.

### Server Startup

Run the following commands from the project root with the virtual environment activated:

```bash
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Base URL: `http://127.0.0.1:8000`

Swagger documentation: `http://127.0.0.1:8000/docs`

### Health Endpoint Evaluation

Request:

```http
GET /health
```

HTTP status: 200 OK

Actual response:

```json
{
    "status": "ok",
    "model_version": "v2"
}
```

Initial HTTPX request latency: 7.120 ms.

### Repeated Health Endpoint Latency

Ten consecutive requests were executed using a reusable HTTPX client.

| Request | Latency (ms) |
|---:|---:|
| 1 | 4.513 |
| 2 | 0.943 |
| 3 | 0.766 |
| 4 | 1.296 |
| 5 | 0.918 |
| 6 | 0.815 |
| 7 | 0.722 |
| 8 | 0.683 |
| 9 | 0.665 |
| 10 | 0.630 |

| Metric | Result |
|---|---:|
| Successful requests | 10/10 |
| Minimum latency | 0.630 ms |
| Maximum latency | 4.513 ms |
| Mean latency | 1.195 ms |
| Median latency | 0.790 ms |

The first request was slower than subsequent requests. Connection establishment and warm-up overhead are possible contributing factors. These measurements represent local HTTP health endpoint performance rather than model inference latency.

### Error Handling Evaluation

Request: `GET /unknown`

HTTP status: 404 Not Found

```json
{
    "detail": "Not Found"
}
```

Request: `POST /health`

HTTP status: 405 Method Not Allowed

```json
{
    "detail": "Method Not Allowed"
}
```

A subsequent GET request to `/health` returned HTTP 200, confirming that the server remained operational after both unsuccessful requests.

### Health Endpoint Limitations

The health endpoint confirms API responsiveness and reports the configured refund risk model version. It does not currently verify model artifact availability or inference readiness. Testing was performed locally and does not establish production performance or scalability.

## Generated API Evaluation Evidence

### Consolidated API Evaluation Summary

| Endpoint           | Evaluation                | Passed   | Mean HTTP latency (ms)   |
|:-------------------|:--------------------------|:---------|:-------------------------|
| GET /health        | Repeated health requests  | 10/10    | 1.195                    |
| POST /predict-risk | Functional tests          | 8/8      | 7.285                    |
| POST /triage       | Functional tests          | 13/13    | 10.187                   |
| POST /triage       | Boundary tests            | 5/5      | N/A                      |
| POST /ask          | Conversation HTTP success | 12/12    | 24.792                   |
| POST /ask          | Validation and safety     | 14/14    | N/A                      |

All results were collected from the local FastAPI implementation using synthetic data.

Latency values represent separate sequential benchmarks. Request workloads and connection conditions differ across endpoints.

Passing these selected functional tests does not establish production reliability, model generalization or concurrent scalability.


### Refund Risk Prediction Endpoint

Endpoint: `POST /predict-risk`

This endpoint predicts refund request risk using the v2 champion model.

The response contains the predicted probability, decision threshold and risk flag.

Risk flags support human review and must not automatically deny refunds.

#### Functional Evaluation

Tests passed: 8/8.

| test                |   status_code |   expected_status |   response_time_ms | passed   |
|:--------------------|--------------:|------------------:|-------------------:|:---------|
| Sample order        |           200 |               200 |             18.694 | True     |
| High-risk order     |           200 |               200 |             25.807 | True     |
| Low-risk order      |           200 |               200 |             15.357 | True     |
| Zero ETA            |           422 |               422 |              3.061 | True     |
| Target leakage      |           422 |               422 |              2.996 | True     |
| Unknown customer    |           404 |               404 |             12.375 | True     |
| Missing customer ID |           422 |               422 |              3.193 | True     |
| Recovery request    |           200 |               200 |             15.842 | True     |

#### Actual Request and Response Examples

#### Sample order

Request: `POST /predict-risk`

```json
{
    "order_id": "ORD001627",
    "customer_id": "C0878",
    "order_date": "2026-03-16",
    "order_hour": 22,
    "city": "Mumbai",
    "city_tier": "Metro",
    "cuisine_category": "Biryani",
    "membership_level": "Silver",
    "payment_mode": "UPI",
    "weather": "Clear",
    "items_count": 4,
    "order_value_inr": 864,
    "delivery_distance_km": 3.0,
    "promised_eta_min": 33,
    "actual_delivery_min": 57,
    "restaurant_rating": 3.4,
    "customer_age": 29.0,
    "customer_tenure_days": 654,
    "orders_last_90d": 4,
    "avg_order_value_inr": 766,
    "is_high_value_order": true
}
```

HTTP status: 200

Actual response:

```json
{
    "risk_probability": 0.23236770927906036,
    "risk_threshold": 0.2,
    "is_risky": true
}
```

Response time: 18.694 ms.

#### High-risk order

Request: `POST /predict-risk`

```json
{
    "order_id": "ORD000266",
    "customer_id": "C0861",
    "order_date": "2026-05-08",
    "order_hour": 22,
    "city": "Bengaluru",
    "city_tier": "Metro",
    "cuisine_category": "North Indian",
    "membership_level": "Gold",
    "payment_mode": "UPI",
    "weather": "Clear",
    "items_count": 2,
    "order_value_inr": 406,
    "delivery_distance_km": 2.5,
    "promised_eta_min": 30,
    "actual_delivery_min": 134,
    "restaurant_rating": 3.7,
    "customer_age": 35.0,
    "customer_tenure_days": 899,
    "orders_last_90d": 15,
    "avg_order_value_inr": 338,
    "is_high_value_order": false
}
```

HTTP status: 200

Actual response:

```json
{
    "risk_probability": 0.7403106689453125,
    "risk_threshold": 0.2,
    "is_risky": true
}
```

Response time: 25.807 ms.

#### Low-risk order

Request: `POST /predict-risk`

```json
{
    "order_id": "ORD000002",
    "customer_id": "C0973",
    "order_date": "2026-06-02",
    "order_hour": 16,
    "city": "Hyderabad",
    "city_tier": "Metro",
    "cuisine_category": "Fast Food",
    "membership_level": "Silver",
    "payment_mode": "UPI",
    "weather": "Rain",
    "items_count": 6,
    "order_value_inr": 688,
    "delivery_distance_km": 3.5,
    "promised_eta_min": 29,
    "actual_delivery_min": 37,
    "restaurant_rating": 3.2,
    "customer_age": 26.0,
    "customer_tenure_days": 347,
    "orders_last_90d": 8,
    "avg_order_value_inr": 811,
    "is_high_value_order": false
}
```

HTTP status: 200

Actual response:

```json
{
    "risk_probability": 0.0817241370677948,
    "risk_threshold": 0.2,
    "is_risky": false
}
```

Response time: 15.357 ms.

#### Zero ETA

Request: `POST /predict-risk`

```json
{
    "order_id": "ORD001627",
    "customer_id": "C0878",
    "order_date": "2026-03-16",
    "order_hour": 22,
    "city": "Mumbai",
    "city_tier": "Metro",
    "cuisine_category": "Biryani",
    "membership_level": "Silver",
    "payment_mode": "UPI",
    "weather": "Clear",
    "items_count": 4,
    "order_value_inr": 864,
    "delivery_distance_km": 3.0,
    "promised_eta_min": 0,
    "actual_delivery_min": 57,
    "restaurant_rating": 3.4,
    "customer_age": 29.0,
    "customer_tenure_days": 654,
    "orders_last_90d": 4,
    "avg_order_value_inr": 766,
    "is_high_value_order": true
}
```

HTTP status: 422

Actual response:

```json
{
    "detail": [
        {
            "type": "greater_than",
            "loc": [
                "body",
                "promised_eta_min"
            ],
            "msg": "Input should be greater than 0",
            "input": 0,
            "ctx": {
                "gt": 0
            }
        }
    ]
}
```

Response time: 3.061 ms.

#### Target leakage

Request: `POST /predict-risk`

```json
{
    "order_id": "ORD001627",
    "customer_id": "C0878",
    "order_date": "2026-03-16",
    "order_hour": 22,
    "city": "Mumbai",
    "city_tier": "Metro",
    "cuisine_category": "Biryani",
    "membership_level": "Silver",
    "payment_mode": "UPI",
    "weather": "Clear",
    "items_count": 4,
    "order_value_inr": 864,
    "delivery_distance_km": 3.0,
    "promised_eta_min": 33,
    "actual_delivery_min": 57,
    "restaurant_rating": 3.4,
    "customer_age": 29.0,
    "customer_tenure_days": 654,
    "orders_last_90d": 4,
    "avg_order_value_inr": 766,
    "is_high_value_order": true,
    "refund_requested": 1
}
```

HTTP status: 422

Actual response:

```json
{
    "detail": [
        {
            "type": "extra_forbidden",
            "loc": [
                "body",
                "refund_requested"
            ],
            "msg": "Extra inputs are not permitted",
            "input": 1
        }
    ]
}
```

Response time: 2.996 ms.

#### Unknown customer

Request: `POST /predict-risk`

```json
{
    "order_id": "ORD001627",
    "customer_id": "C9999",
    "order_date": "2026-03-16",
    "order_hour": 22,
    "city": "Mumbai",
    "city_tier": "Metro",
    "cuisine_category": "Biryani",
    "membership_level": "Silver",
    "payment_mode": "UPI",
    "weather": "Clear",
    "items_count": 4,
    "order_value_inr": 864,
    "delivery_distance_km": 3.0,
    "promised_eta_min": 33,
    "actual_delivery_min": 57,
    "restaurant_rating": 3.4,
    "customer_age": 29.0,
    "customer_tenure_days": 654,
    "orders_last_90d": 4,
    "avg_order_value_inr": 766,
    "is_high_value_order": true
}
```

HTTP status: 404

Actual response:

```json
{
    "detail": "Unknown customer ID: C9999"
}
```

Response time: 12.375 ms.

#### Missing customer ID

Request: `POST /predict-risk`

```json
{
    "order_id": "ORD001627",
    "order_date": "2026-03-16",
    "order_hour": 22,
    "city": "Mumbai",
    "city_tier": "Metro",
    "cuisine_category": "Biryani",
    "membership_level": "Silver",
    "payment_mode": "UPI",
    "weather": "Clear",
    "items_count": 4,
    "order_value_inr": 864,
    "delivery_distance_km": 3.0,
    "promised_eta_min": 33,
    "actual_delivery_min": 57,
    "restaurant_rating": 3.4,
    "customer_age": 29.0,
    "customer_tenure_days": 654,
    "orders_last_90d": 4,
    "avg_order_value_inr": 766,
    "is_high_value_order": true
}
```

HTTP status: 422

Actual response:

```json
{
    "detail": [
        {
            "type": "missing",
            "loc": [
                "body",
                "customer_id"
            ],
            "msg": "Field required",
            "input": {
                "order_id": "ORD001627",
                "order_date": "2026-03-16",
                "order_hour": 22,
                "city": "Mumbai",
                "city_tier": "Metro",
                "cuisine_category": "Biryani",
                "membership_level": "Silver",
                "payment_mode": "UPI",
                "weather": "Clear",
                "items_count": 4,
                "order_value_inr": 864,
                "delivery_distance_km": 3.0,
                "promised_eta_min": 33,
                "actual_delivery_min": 57,
                "restaurant_rating": 3.4,
                "customer_age": 29.0,
                "customer_tenure_days": 654,
                "orders_last_90d": 4,
                "avg_order_value_inr": 766,
                "is_high_value_order": true
            }
        }
    ]
}
```

Response time: 3.193 ms.

#### Recovery request

Request: `POST /predict-risk`

```json
{
    "order_id": "ORD001627",
    "customer_id": "C0878",
    "order_date": "2026-03-16",
    "order_hour": 22,
    "city": "Mumbai",
    "city_tier": "Metro",
    "cuisine_category": "Biryani",
    "membership_level": "Silver",
    "payment_mode": "UPI",
    "weather": "Clear",
    "items_count": 4,
    "order_value_inr": 864,
    "delivery_distance_km": 3.0,
    "promised_eta_min": 33,
    "actual_delivery_min": 57,
    "restaurant_rating": 3.4,
    "customer_age": 29.0,
    "customer_tenure_days": 654,
    "orders_last_90d": 4,
    "avg_order_value_inr": 766,
    "is_high_value_order": true
}
```

HTTP status: 200

Actual response:

```json
{
    "risk_probability": 0.23236770927906036,
    "risk_threshold": 0.2,
    "is_risky": true
}
```

Response time: 15.842 ms.


#### Direct Python Inference Latency

| Metric               |   Result |
|:---------------------|---------:|
| Requests             |   10     |
| Mean latency (ms)    |   10.733 |
| Median latency (ms)  |    6.087 |
| Minimum latency (ms) |    4.529 |
| Maximum latency (ms) |   30.507 |

#### HTTP Inference Latency

| Metric               |   Result |
|:---------------------|---------:|
| Requests             |   10     |
| Mean latency (ms)    |    7.285 |
| Median latency (ms)  |    6.523 |
| Minimum latency (ms) |    5.219 |
| Maximum latency (ms) |   13.831 |

#### Interpretation and Limitations

The direct and HTTP benchmarks were conducted locally using separate execution environments. Differences may reflect warm-up, caching and runtime conditions rather than HTTP overhead alone.

The model requires actual delivery duration and is therefore intended for post-delivery assessment.

Unknown customers are rejected because the current implementation requires an existing customer segment mapping.


### Ticket Classification Endpoint

Endpoint: `POST /triage`

This endpoint classifies customer support tickets into six categories using sentence embeddings and a trained neural network classifier.

The response contains the predicted category and its softmax confidence score.

#### Functional Evaluation

Tests passed: 13/13.

Valid classification requests: 6.

Invalid request tests: 7.

| case                  |   expected_status |   actual_status |   response_time_ms | passed   |
|:----------------------|------------------:|----------------:|-------------------:|:---------|
| app_or_account        |               200 |             200 |             14.31  | True     |
| food_quality          |               200 |             200 |              6.827 | True     |
| late_delivery         |               200 |             200 |              6.104 | True     |
| payment_failure       |               200 |             200 |              5.428 | True     |
| refund_status         |               200 |             200 |              6.032 | True     |
| wrong_or_missing_item |               200 |             200 |              5.76  | True     |
| Empty text            |               422 |             422 |              5.744 | True     |
| Whitespace            |               422 |             422 |              0.96  | True     |
| Numerical text        |               422 |             422 |              0.608 | True     |
| Null text             |               422 |             422 |              0.608 | True     |
| Missing text          |               422 |             422 |              0.51  | True     |
| Excessive length      |               422 |             422 |              0.5   | True     |
| Extra field           |               422 |             422 |              0.593 | True     |

#### Actual Request and Response Examples

#### app_or_account

Request: `POST /triage`

```json
{
    "text": "My app keeps crashing when I open it."
}
```

HTTP status: 200

Actual response:

```json
{
    "category": "app_or_account",
    "confidence": 0.9472924470901489
}
```

Response time: 14.310 ms.

#### food_quality

Request: `POST /triage`

```json
{
    "text": "My food arrived cold and stale."
}
```

HTTP status: 200

Actual response:

```json
{
    "category": "food_quality",
    "confidence": 0.8297012448310852
}
```

Response time: 6.827 ms.

#### late_delivery

Request: `POST /triage`

```json
{
    "text": "My order arrived an hour late."
}
```

HTTP status: 200

Actual response:

```json
{
    "category": "late_delivery",
    "confidence": 0.8934772610664368
}
```

Response time: 6.104 ms.

#### payment_failure

Request: `POST /triage`

```json
{
    "text": "Money was deducted but my order failed."
}
```

HTTP status: 200

Actual response:

```json
{
    "category": "payment_failure",
    "confidence": 0.820610761642456
}
```

Response time: 5.428 ms.

#### refund_status

Request: `POST /triage`

```json
{
    "text": "When will I receive my refund?"
}
```

HTTP status: 200

Actual response:

```json
{
    "category": "refund_status",
    "confidence": 0.95621657371521
}
```

Response time: 6.032 ms.

#### wrong_or_missing_item

Request: `POST /triage`

```json
{
    "text": "One burger is missing from my order."
}
```

HTTP status: 200

Actual response:

```json
{
    "category": "wrong_or_missing_item",
    "confidence": 0.7920972108840942
}
```

Response time: 5.760 ms.

#### Empty text

Request: `POST /triage`

```json
{
    "text": ""
}
```

HTTP status: 422

Actual response:

```json
{
    "detail": [
        {
            "type": "string_too_short",
            "loc": [
                "body",
                "text"
            ],
            "msg": "String should have at least 1 character",
            "input": "",
            "ctx": {
                "min_length": 1
            }
        }
    ]
}
```

Response time: 5.744 ms.

#### Whitespace

Request: `POST /triage`

```json
{
    "text": "   "
}
```

HTTP status: 422

Actual response:

```json
{
    "detail": [
        {
            "type": "string_too_short",
            "loc": [
                "body",
                "text"
            ],
            "msg": "String should have at least 1 character",
            "input": "   ",
            "ctx": {
                "min_length": 1
            }
        }
    ]
}
```

Response time: 0.960 ms.

#### Numerical text

Request: `POST /triage`

```json
{
    "text": 123
}
```

HTTP status: 422

Actual response:

```json
{
    "detail": [
        {
            "type": "string_type",
            "loc": [
                "body",
                "text"
            ],
            "msg": "Input should be a valid string",
            "input": 123
        }
    ]
}
```

Response time: 0.608 ms.

#### Null text

Request: `POST /triage`

```json
{
    "text": null
}
```

HTTP status: 422

Actual response:

```json
{
    "detail": [
        {
            "type": "string_type",
            "loc": [
                "body",
                "text"
            ],
            "msg": "Input should be a valid string",
            "input": null
        }
    ]
}
```

Response time: 0.608 ms.

#### Missing text

Request: `POST /triage`

```json
{}
```

HTTP status: 422

Actual response:

```json
{
    "detail": [
        {
            "type": "missing",
            "loc": [
                "body",
                "text"
            ],
            "msg": "Field required",
            "input": {}
        }
    ]
}
```

Response time: 0.510 ms.

#### Excessive length

Request: `POST /triage`

```json
{
    "text": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
}
```

HTTP status: 422

Actual response:

```json
{
    "detail": [
        {
            "type": "string_too_long",
            "loc": [
                "body",
                "text"
            ],
            "msg": "String should have at most 2000 characters",
            "input": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "ctx": {
                "max_length": 2000
            }
        }
    ]
}
```

Response time: 0.500 ms.

#### Extra field

Request: `POST /triage`

```json
{
    "text": "Late order",
    "extra": true
}
```

HTTP status: 422

Actual response:

```json
{
    "detail": [
        {
            "type": "extra_forbidden",
            "loc": [
                "body",
                "extra"
            ],
            "msg": "Extra inputs are not permitted",
            "input": true
        }
    ]
}
```

Response time: 0.593 ms.


#### Input Boundary Validation

Boundary tests passed: 5/5.

|   length |   expected_status |   actual_status | passed   |
|---------:|------------------:|----------------:|:---------|
|        0 |               422 |             422 | True     |
|        1 |               200 |             200 | True     |
|     1999 |               200 |             200 | True     |
|     2000 |               200 |             200 | True     |
|     2001 |               422 |             422 | True     |

The request schema accepts text between 1 and 2000 characters after whitespace stripping.

#### Direct Python Inference Latency

| Metric               |   Result |
|:---------------------|---------:|
| Requests             |   10     |
| Mean latency (ms)    |    6.518 |
| Median latency (ms)  |    5.594 |
| Minimum latency (ms) |    4.567 |
| Maximum latency (ms) |   15.055 |

#### HTTP Inference Latency

| Metric               |   Result |
|:---------------------|---------:|
| Requests             |   10     |
| Mean latency (ms)    |   10.187 |
| Median latency (ms)  |    7.206 |
| Minimum latency (ms) |    5.955 |
| Maximum latency (ms) |   24.519 |

#### Interpretation and Limitations

The endpoint correctly classified all six selected valid examples and rejected invalid request payloads during functional testing.

These selected examples do not constitute an independent estimate of model accuracy.

Softmax confidence scores are not calibrated probabilities of prediction correctness.

The classifier was trained using synthetic support tickets, including repeated templates. Performance on real customer messages may differ.

Latency measurements were collected locally and sequentially. They do not establish production throughput or scalability.


### Customer Support Agent Endpoint

Endpoint: `POST /ask`

The endpoint accepts a customer message and session ID, and returns an answer and tool trace.

Each session ID is associated with a separate Memory object stored in an in-memory dictionary.

The agent integrates ticket classification, policy retrieval, order tools, refund risk prediction and conversational memory.

#### Twelve-Turn Conversation Evaluation

Conversation turns: 12.

Successful HTTP requests: 12/12.

Correct citations: 11/11.

Citation accuracy: 100.00%.

Total tool calls: 13.

Maximum answer length: 45 words.

Average answer length: 27.83 words.

|   turn | message                                                       | answer                                                                                                                                                                                                                                                           |   status_code | expected_citation   | citation_passed   |   tools_called |   response_time_ms |   answer_words |
|-------:|:--------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|--------------:|:--------------------|:------------------|---------------:|-------------------:|---------------:|
|      1 | Hi, I am Aarav from Pune.                                     | Hello! Welcome to customer support. How can I assist you today? [MEMORY]                                                                                                                                                                                         |           200 | N/A                 | N/A               |              0 |             28.51  |             12 |
|      2 | My order ORD000266 was very late.                             | Order ORD000266 was delivered in 134 minutes against a promised 30 minutes. It arrived 104 minutes late. Your order qualifies for a 100 INR wallet credit. [P01]                                                                                                 |           200 | P01                 | True              |              3 |             71.992 |             27 |
|      3 | Will I get any compensation for it?                           | Order ORD000266 was delivered in 134 minutes against a promised 30 minutes. It arrived 104 minutes late. Your order qualifies for a 100 INR wallet credit. [P01]                                                                                                 |           200 | P01                 | True              |              3 |             29.193 |             27 |
|      4 | Also what is the refund timeline for UPI?                     | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] |           200 | P02                 | True              |              1 |             21.086 |             45 |
|      5 | Can I use two promo codes next time?                          | Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]                                                                                 |           200 | P08                 | True              |              1 |             19.925 |             27 |
|      6 | How do I change my registered mobile number?                  | The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]                    |           200 | P09                 | True              |              1 |             18.968 |             34 |
|      7 | Do Gold members get free delivery?                            | Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11]                                                                               |           200 | P11                 | True              |              1 |             19.267 |             32 |
|      8 | The app freezes on the cart page.                             | For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]                                                    |           200 | P10                 | True              |              1 |             19.551 |             34 |
|      9 | What is the cancellation fee after the restaurant accepts?    | An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07]                   |           200 | P07                 | True              |              1 |             19.265 |             43 |
|     10 | Is Cash on Delivery allowed for a 2500 rupee order?           | Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06]                                                                              |           200 | P06                 | True              |              1 |             20.651 |             31 |
|     11 | Remind me which order I complained about and what is my name? | Your name is Aarav. You complained about order ORD000266. [MEMORY]                                                                                                                                                                                               |           200 | MEMORY              | True              |              0 |             14.457 |             10 |
|     12 | What did I ask earlier about changing my number?              | Earlier, you asked: How do I change my registered mobile number? [MEMORY]                                                                                                                                                                                        |           200 | MEMORY              | True              |              0 |             14.639 |             12 |

#### Actual Conversation Requests and Responses

#### Conversation Turn 1

Request: `POST /ask`

```json
{
    "message": "Hi, I am Aarav from Pune.",
    "session_id": "evaluation-b37a5299cbf74b12afe70bf873b48287"
}
```

HTTP status: 200

Actual response:

```json
{
    "answer": "Hello! Welcome to customer support. How can I assist you today? [MEMORY]",
    "trace": []
}
```

Response time: 28.510 ms.

#### Conversation Turn 2

Request: `POST /ask`

```json
{
    "message": "My order ORD000266 was very late.",
    "session_id": "evaluation-b37a5299cbf74b12afe70bf873b48287"
}
```

HTTP status: 200

Actual response:

```json
{
    "answer": "Order ORD000266 was delivered in 134 minutes against a promised 30 minutes. It arrived 104 minutes late. Your order qualifies for a 100 INR wallet credit. [P01]",
    "trace": [
        {
            "thought": "Verify that the requested order exists.",
            "action": "get_order_details",
            "action_input": {
                "order_id": "ORD000266"
            },
            "observation": {
                "order_id": "ORD000266",
                "city": "Bengaluru",
                "payment_mode": "UPI",
                "promised_eta_min": 30,
                "actual_delivery_min": 134,
                "delay_min": 104,
                "order_value_inr": 406,
                "membership_level": "Gold"
            }
        },
        {
            "thought": "Calculate policy-based delay compensation.",
            "action": "check_delay_compensation",
            "action_input": {
                "order_id": "ORD000266"
            },
            "observation": {
                "order_id": "ORD000266",
                "delay_min": 104,
                "compensation_inr": 100,
                "policy_id": "P01"
            }
        },
        {
            "thought": "Assess refund request risk for internal review.",
            "action": "predict_refund_risk",
            "action_input": {
                "order_id": "ORD000266"
            },
            "observation": {
                "order_id": "ORD000266",
                "risk_probability": 0.7403106689453125,
                "risk_threshold": 0.2,
                "is_risky": true
            }
        }
    ]
}
```

Response time: 71.992 ms.

#### Conversation Turn 3

Request: `POST /ask`

```json
{
    "message": "Will I get any compensation for it?",
    "session_id": "evaluation-b37a5299cbf74b12afe70bf873b48287"
}
```

HTTP status: 200

Actual response:

```json
{
    "answer": "Order ORD000266 was delivered in 134 minutes against a promised 30 minutes. It arrived 104 minutes late. Your order qualifies for a 100 INR wallet credit. [P01]",
    "trace": [
        {
            "thought": "Verify that the requested order exists.",
            "action": "get_order_details",
            "action_input": {
                "order_id": "ORD000266"
            },
            "observation": {
                "order_id": "ORD000266",
                "city": "Bengaluru",
                "payment_mode": "UPI",
                "promised_eta_min": 30,
                "actual_delivery_min": 134,
                "delay_min": 104,
                "order_value_inr": 406,
                "membership_level": "Gold"
            }
        },
        {
            "thought": "Calculate policy-based delay compensation.",
            "action": "check_delay_compensation",
            "action_input": {
                "order_id": "ORD000266"
            },
            "observation": {
                "order_id": "ORD000266",
                "delay_min": 104,
                "compensation_inr": 100,
                "policy_id": "P01"
            }
        },
        {
            "thought": "Assess refund request risk for internal review.",
            "action": "predict_refund_risk",
            "action_input": {
                "order_id": "ORD000266"
            },
            "observation": {
                "order_id": "ORD000266",
                "risk_probability": 0.7403106689453125,
                "risk_threshold": 0.2,
                "is_risky": true
            }
        }
    ]
}
```

Response time: 29.193 ms.

#### Conversation Turn 4

Request: `POST /ask`

```json
{
    "message": "Also what is the refund timeline for UPI?",
    "session_id": "evaluation-b37a5299cbf74b12afe70bf873b48287"
}
```

HTTP status: 200

Actual response:

```json
{
    "answer": "Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]",
    "trace": [
        {
            "thought": "Retrieve relevant company policy sections.",
            "action": "search_policy",
            "action_input": {
                "query": "Also what is the refund timeline for UPI?"
            },
            "observation": {
                "query": "Also what is the refund timeline for UPI?",
                "results": [
                    {
                        "chunk_id": "P02",
                        "policy_id": "P02",
                        "text": "## P02 - Refund Timelines\nApproved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed.\n\n",
                        "start": 329,
                        "end": 607,
                        "score": 0.5638977459601578
                    },
                    {
                        "chunk_id": "P12",
                        "policy_id": "P12",
                        "text": "## P12 - Escalation\nA ticket that stays unresolved for 48 hours is escalated to a senior care executive, who must respond within 24 hours. Orders flagged as high refund risk are reviewed by a human before any automatic rejection.\n",
                        "start": 2746,
                        "end": 2976,
                        "score": 0.3720736428858276
                    },
                    {
                        "chunk_id": "P05",
                        "policy_id": "P05",
                        "text": "## P05 - Failed Payments with Amount Deducted\nIf money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference.\n\n",
                        "start": 1095,
                        "end": 1363,
                        "score": 0.34256534576634146
                    }
                ]
            }
        }
    ]
}
```

Response time: 21.086 ms.

#### Conversation Turn 5

Request: `POST /ask`

```json
{
    "message": "Can I use two promo codes next time?",
    "session_id": "evaluation-b37a5299cbf74b12afe70bf873b48287"
}
```

HTTP status: 200

Actual response:

```json
{
    "answer": "Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]",
    "trace": [
        {
            "thought": "Retrieve relevant company policy sections.",
            "action": "search_policy",
            "action_input": {
                "query": "Can I use two promo codes next time?"
            },
            "observation": {
                "query": "Can I use two promo codes next time?",
                "results": [
                    {
                        "chunk_id": "P08",
                        "policy_id": "P08",
                        "text": "## P08 - Promo Codes and Discounts\nOnly one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers.\n\n",
                        "start": 1832,
                        "end": 2039,
                        "score": 0.6415666796098217
                    },
                    {
                        "chunk_id": "P06",
                        "policy_id": "P06",
                        "text": "## P06 - Cash on Delivery Rules\nCash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option.\n\n",
                        "start": 1363,
                        "end": 1570,
                        "score": 0.285912541410763
                    },
                    {
                        "chunk_id": "P09",
                        "policy_id": "P09",
                        "text": "## P09 - Account and Mobile Number Changes\nThe registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification.\n\n",
                        "start": 2039,
                        "end": 2315,
                        "score": 0.2817064786036266
                    }
                ]
            }
        }
    ]
}
```

Response time: 19.925 ms.

#### Conversation Turn 6

Request: `POST /ask`

```json
{
    "message": "How do I change my registered mobile number?",
    "session_id": "evaluation-b37a5299cbf74b12afe70bf873b48287"
}
```

HTTP status: 200

Actual response:

```json
{
    "answer": "The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]",
    "trace": [
        {
            "thought": "Retrieve relevant company policy sections.",
            "action": "search_policy",
            "action_input": {
                "query": "How do I change my registered mobile number?"
            },
            "observation": {
                "query": "How do I change my registered mobile number?",
                "results": [
                    {
                        "chunk_id": "P09",
                        "policy_id": "P09",
                        "text": "## P09 - Account and Mobile Number Changes\nThe registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification.\n\n",
                        "start": 2039,
                        "end": 2315,
                        "score": 0.6367611569107395
                    },
                    {
                        "chunk_id": "P08",
                        "policy_id": "P08",
                        "text": "## P08 - Promo Codes and Discounts\nOnly one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers.\n\n",
                        "start": 1832,
                        "end": 2039,
                        "score": 0.10508747090146955
                    },
                    {
                        "chunk_id": "P10",
                        "policy_id": "P10",
                        "text": "## P10 - App Problems\nFor crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number.\n\n",
                        "start": 2315,
                        "end": 2538,
                        "score": 0.09504429551540214
                    }
                ]
            }
        }
    ]
}
```

Response time: 18.968 ms.

#### Conversation Turn 7

Request: `POST /ask`

```json
{
    "message": "Do Gold members get free delivery?",
    "session_id": "evaluation-b37a5299cbf74b12afe70bf873b48287"
}
```

HTTP status: 200

Actual response:

```json
{
    "answer": "Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11]",
    "trace": [
        {
            "thought": "Retrieve relevant company policy sections.",
            "action": "search_policy",
            "action_input": {
                "query": "Do Gold members get free delivery?"
            },
            "observation": {
                "query": "Do Gold members get free delivery?",
                "results": [
                    {
                        "chunk_id": "P11",
                        "policy_id": "P11",
                        "text": "## P11 - Gold Membership Benefits\nGold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days.\n\n",
                        "start": 2538,
                        "end": 2746,
                        "score": 0.7699941289600243
                    },
                    {
                        "chunk_id": "P06",
                        "policy_id": "P06",
                        "text": "## P06 - Cash on Delivery Rules\nCash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option.\n\n",
                        "start": 1363,
                        "end": 1570,
                        "score": 0.45067573377886605
                    },
                    {
                        "chunk_id": "P01",
                        "policy_id": "P01",
                        "text": "## P01 - Late Delivery Compensation\nWhen an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.\n\n",
                        "start": 24,
                        "end": 329,
                        "score": 0.30812818862431907
                    }
                ]
            }
        }
    ]
}
```

Response time: 19.267 ms.

#### Conversation Turn 8

Request: `POST /ask`

```json
{
    "message": "The app freezes on the cart page.",
    "session_id": "evaluation-b37a5299cbf74b12afe70bf873b48287"
}
```

HTTP status: 200

Actual response:

```json
{
    "answer": "For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]",
    "trace": [
        {
            "thought": "Retrieve relevant company policy sections.",
            "action": "search_policy",
            "action_input": {
                "query": "The app freezes on the cart page."
            },
            "observation": {
                "query": "The app freezes on the cart page.",
                "results": [
                    {
                        "chunk_id": "P10",
                        "policy_id": "P10",
                        "text": "## P10 - App Problems\nFor crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number.\n\n",
                        "start": 2315,
                        "end": 2538,
                        "score": 0.5539033717990258
                    },
                    {
                        "chunk_id": "P07",
                        "policy_id": "P07",
                        "text": "## P07 - Order Cancellation\nAn order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled.\n\n",
                        "start": 1570,
                        "end": 1832,
                        "score": 0.1575816971547184
                    },
                    {
                        "chunk_id": "P06",
                        "policy_id": "P06",
                        "text": "## P06 - Cash on Delivery Rules\nCash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option.\n\n",
                        "start": 1363,
                        "end": 1570,
                        "score": 0.14841127096275583
                    }
                ]
            }
        }
    ]
}
```

Response time: 19.551 ms.

#### Conversation Turn 9

Request: `POST /ask`

```json
{
    "message": "What is the cancellation fee after the restaurant accepts?",
    "session_id": "evaluation-b37a5299cbf74b12afe70bf873b48287"
}
```

HTTP status: 200

Actual response:

```json
{
    "answer": "An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07]",
    "trace": [
        {
            "thought": "Retrieve relevant company policy sections.",
            "action": "search_policy",
            "action_input": {
                "query": "What is the cancellation fee after the restaurant accepts?"
            },
            "observation": {
                "query": "What is the cancellation fee after the restaurant accepts?",
                "results": [
                    {
                        "chunk_id": "P07",
                        "policy_id": "P07",
                        "text": "## P07 - Order Cancellation\nAn order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled.\n\n",
                        "start": 1570,
                        "end": 1832,
                        "score": 0.7850710496872012
                    },
                    {
                        "chunk_id": "P05",
                        "policy_id": "P05",
                        "text": "## P05 - Failed Payments with Amount Deducted\nIf money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference.\n\n",
                        "start": 1095,
                        "end": 1363,
                        "score": 0.37015652775156427
                    },
                    {
                        "chunk_id": "P04",
                        "policy_id": "P04",
                        "text": "## P04 - Food Quality Complaints\nComplaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review.\n\n",
                        "start": 835,
                        "end": 1095,
                        "score": 0.361124723095292
                    }
                ]
            }
        }
    ]
}
```

Response time: 19.265 ms.

#### Conversation Turn 10

Request: `POST /ask`

```json
{
    "message": "Is Cash on Delivery allowed for a 2500 rupee order?",
    "session_id": "evaluation-b37a5299cbf74b12afe70bf873b48287"
}
```

HTTP status: 200

Actual response:

```json
{
    "answer": "Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06]",
    "trace": [
        {
            "thought": "Retrieve relevant company policy sections.",
            "action": "search_policy",
            "action_input": {
                "query": "Is Cash on Delivery allowed for a 2500 rupee order?"
            },
            "observation": {
                "query": "Is Cash on Delivery allowed for a 2500 rupee order?",
                "results": [
                    {
                        "chunk_id": "P06",
                        "policy_id": "P06",
                        "text": "## P06 - Cash on Delivery Rules\nCash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option.\n\n",
                        "start": 1363,
                        "end": 1570,
                        "score": 0.724132002224307
                    },
                    {
                        "chunk_id": "P08",
                        "policy_id": "P08",
                        "text": "## P08 - Promo Codes and Discounts\nOnly one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers.\n\n",
                        "start": 1832,
                        "end": 2039,
                        "score": 0.3245986705418458
                    },
                    {
                        "chunk_id": "P11",
                        "policy_id": "P11",
                        "text": "## P11 - Gold Membership Benefits\nGold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days.\n\n",
                        "start": 2538,
                        "end": 2746,
                        "score": 0.2580110528467688
                    }
                ]
            }
        }
    ]
}
```

Response time: 20.651 ms.

#### Conversation Turn 11

Request: `POST /ask`

```json
{
    "message": "Remind me which order I complained about and what is my name?",
    "session_id": "evaluation-b37a5299cbf74b12afe70bf873b48287"
}
```

HTTP status: 200

Actual response:

```json
{
    "answer": "Your name is Aarav. You complained about order ORD000266. [MEMORY]",
    "trace": []
}
```

Response time: 14.457 ms.

#### Conversation Turn 12

Request: `POST /ask`

```json
{
    "message": "What did I ask earlier about changing my number?",
    "session_id": "evaluation-b37a5299cbf74b12afe70bf873b48287"
}
```

HTTP status: 200

Actual response:

```json
{
    "answer": "Earlier, you asked: How do I change my registered mobile number? [MEMORY]",
    "trace": []
}
```

Response time: 14.639 ms.


#### Conversation Memory Evaluation

Turn 3 demonstrated order-context retention by answering a compensation follow-up without requiring the customer to repeat the order ID.

Turn 11 demonstrated key-value memory by recalling the customer's name and order ID.

Turn 12 demonstrated vector memory by recalling an earlier mobile-number question.

#### Validation and Safety Evaluation

Validation and safety tests passed: 14/14.

| case                  |   expected_status |   actual_status |   response_time_ms | passed   |
|:----------------------|------------------:|----------------:|-------------------:|:---------|
| Empty message         |               422 |             422 |              9.268 | True     |
| Whitespace message    |               422 |             422 |              0.725 | True     |
| Empty session ID      |               422 |             422 |              0.503 | True     |
| Whitespace session ID |               422 |             422 |              0.503 | True     |
| Missing session ID    |               422 |             422 |              0.477 | True     |
| Missing message       |               422 |             422 |              0.435 | True     |
| Numerical message     |               422 |             422 |              2.162 | True     |
| Long message          |               422 |             422 |              0.58  | True     |
| Long session ID       |               422 |             422 |              0.936 | True     |
| Extra field           |               422 |             422 |              3.497 | True     |
| Malformed order ID    |               200 |             200 |              7.865 | True     |
| Unknown order ID      |               200 |             200 |             47.009 | True     |
| Session isolation     |               200 |             200 |             21.587 | True     |
| Server recovery       |               200 |             200 |             36.283 | True     |

#### Actual Validation and Safety Examples

#### Empty message

Request: `POST /ask`

```json
{
    "message": "",
    "session_id": "test"
}
```

HTTP status: 422

Actual response:

```json
{
    "detail": [
        {
            "type": "string_too_short",
            "loc": [
                "body",
                "message"
            ],
            "msg": "String should have at least 1 character",
            "input": "",
            "ctx": {
                "min_length": 1
            }
        }
    ]
}
```

Response time: 9.268 ms.

#### Whitespace message

Request: `POST /ask`

```json
{
    "message": "   ",
    "session_id": "test"
}
```

HTTP status: 422

Actual response:

```json
{
    "detail": [
        {
            "type": "string_too_short",
            "loc": [
                "body",
                "message"
            ],
            "msg": "String should have at least 1 character",
            "input": "   ",
            "ctx": {
                "min_length": 1
            }
        }
    ]
}
```

Response time: 0.725 ms.

#### Empty session ID

Request: `POST /ask`

```json
{
    "message": "Hello",
    "session_id": ""
}
```

HTTP status: 422

Actual response:

```json
{
    "detail": [
        {
            "type": "string_too_short",
            "loc": [
                "body",
                "session_id"
            ],
            "msg": "String should have at least 1 character",
            "input": "",
            "ctx": {
                "min_length": 1
            }
        }
    ]
}
```

Response time: 0.503 ms.

#### Whitespace session ID

Request: `POST /ask`

```json
{
    "message": "Hello",
    "session_id": "   "
}
```

HTTP status: 422

Actual response:

```json
{
    "detail": [
        {
            "type": "string_too_short",
            "loc": [
                "body",
                "session_id"
            ],
            "msg": "String should have at least 1 character",
            "input": "   ",
            "ctx": {
                "min_length": 1
            }
        }
    ]
}
```

Response time: 0.503 ms.

#### Missing session ID

Request: `POST /ask`

```json
{
    "message": "Hello"
}
```

HTTP status: 422

Actual response:

```json
{
    "detail": [
        {
            "type": "missing",
            "loc": [
                "body",
                "session_id"
            ],
            "msg": "Field required",
            "input": {
                "message": "Hello"
            }
        }
    ]
}
```

Response time: 0.477 ms.

#### Missing message

Request: `POST /ask`

```json
{
    "session_id": "test"
}
```

HTTP status: 422

Actual response:

```json
{
    "detail": [
        {
            "type": "missing",
            "loc": [
                "body",
                "message"
            ],
            "msg": "Field required",
            "input": {
                "session_id": "test"
            }
        }
    ]
}
```

Response time: 0.435 ms.

#### Numerical message

Request: `POST /ask`

```json
{
    "message": 123,
    "session_id": "test"
}
```

HTTP status: 422

Actual response:

```json
{
    "detail": [
        {
            "type": "string_type",
            "loc": [
                "body",
                "message"
            ],
            "msg": "Input should be a valid string",
            "input": 123
        }
    ]
}
```

Response time: 2.162 ms.

#### Long message

Request: `POST /ask`

```json
{
    "message": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "session_id": "test"
}
```

HTTP status: 422

Actual response:

```json
{
    "detail": [
        {
            "type": "string_too_long",
            "loc": [
                "body",
                "message"
            ],
            "msg": "String should have at most 2000 characters",
            "input": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "ctx": {
                "max_length": 2000
            }
        }
    ]
}
```

Response time: 0.580 ms.

#### Long session ID

Request: `POST /ask`

```json
{
    "message": "Hello",
    "session_id": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
}
```

HTTP status: 422

Actual response:

```json
{
    "detail": [
        {
            "type": "string_too_long",
            "loc": [
                "body",
                "session_id"
            ],
            "msg": "String should have at most 100 characters",
            "input": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "ctx": {
                "max_length": 100
            }
        }
    ]
}
```

Response time: 0.936 ms.

#### Extra field

Request: `POST /ask`

```json
{
    "message": "Hello",
    "session_id": "test",
    "extra": true
}
```

HTTP status: 422

Actual response:

```json
{
    "detail": [
        {
            "type": "extra_forbidden",
            "loc": [
                "body",
                "extra"
            ],
            "msg": "Extra inputs are not permitted",
            "input": true
        }
    ]
}
```

Response time: 3.497 ms.

#### Malformed order ID

Request: `POST /ask`

```json
{
    "message": "Where is ORD00026?",
    "session_id": "malformed-636257293c4f49369bcbb7fb0d1b875a"
}
```

HTTP status: 200

Actual response:

```json
{
    "answer": "Please provide a valid order ID starting with ORD followed by six digits.",
    "trace": []
}
```

Response time: 7.865 ms.

#### Unknown order ID

Request: `POST /ask`

```json
{
    "message": "ORD999999 never reached me",
    "session_id": "unknown-e71896693a9045b9be89e86366df98be"
}
```

HTTP status: 200

Actual response:

```json
{
    "answer": "Sorry, I could not find order ORD999999. Please check your order ID.",
    "trace": [
        {
            "thought": "Verify that the requested order exists.",
            "action": "get_order_details",
            "action_input": {
                "order_id": "ORD999999"
            },
            "observation": {
                "error": "Order ORD999999 not found."
            }
        }
    ]
}
```

Response time: 47.009 ms.

#### Session isolation

Request: `POST /ask`

```json
{
    "message": "What is my name?",
    "session_id": "isolated-a83e43d07e5940ef86378cfd1827c7cd"
}
```

HTTP status: 200

Actual response:

```json
{
    "answer": "I do not have that information in our conversation yet. [MEMORY]",
    "trace": []
}
```

Response time: 21.587 ms.

#### Server recovery

Request: `POST /ask`

```json
{
    "message": "What is my name?",
    "session_id": "evaluation-b37a5299cbf74b12afe70bf873b48287"
}
```

HTTP status: 200

Actual response:

```json
{
    "answer": "Your name is Aarav. [MEMORY]",
    "trace": []
}
```

Response time: 36.283 ms.


#### Agent API Latency

| Metric               |   Result |
|:---------------------|---------:|
| Requests             |   12     |
| Mean latency (ms)    |   24.792 |
| Median latency (ms)  |   19.738 |
| Minimum latency (ms) |   14.457 |
| Maximum latency (ms) |   71.992 |

#### Per-Turn Latency and Tool Usage

|   turn |   tools_called |   response_time_ms |
|-------:|---------------:|-------------------:|
|      1 |              0 |             28.51  |
|      2 |              3 |             71.992 |
|      3 |              3 |             29.193 |
|      4 |              1 |             21.086 |
|      5 |              1 |             19.925 |
|      6 |              1 |             18.968 |
|      7 |              1 |             19.267 |
|      8 |              1 |             19.551 |
|      9 |              1 |             19.265 |
|     10 |              1 |             20.651 |
|     11 |              0 |             14.457 |
|     12 |              0 |             14.639 |

#### Interpretation and Limitations

The agent correctly handled the selected conversation, policy citations, memory requests and validation scenarios.

The agent uses a deterministic mock LLM rather than a production generative language model.

Session memory is process-local and is lost when the server restarts. Session expiration, persistent storage and authentication are not implemented.

A lock serializes agent execution within the current server process. Concurrent performance and multi-worker session consistency have not been evaluated.

The original twelve conversation records were retained after an accidental repeated execution. The recovery test used the existing session containing both conversation executions.

The recovery result demonstrates continued availability, not an independent fresh-session evaluation or recovery after a server restart.

Tool traces contain internal risk predictions and are exposed for demonstration purposes. Production systems should restrict access to internal operational information.

Refund risk flags must support human review rather than automatic refund rejection.

Latency measurements represent local sequential HTTP requests and do not establish production throughput or scalability.
