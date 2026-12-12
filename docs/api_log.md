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

Pending Part F implementation.