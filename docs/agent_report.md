# Part E — Agent Architecture and Evaluation

## Runtime Compatibility and Stability

During integration of the XGBoost refund risk model and the PyTorch-based sentence embedding pipeline, the application encountered a segmentation fault and a subsequent retrieval hang on an Apple Silicon macOS environment.

### Diagnostic Findings

- Python version: 3.11.9
- XGBoost version: 3.2.0
- PyTorch version: 2.15.0
- Package dependency validation: No broken requirements found.
- Independent XGBoost inference: Successful.
- Independent semantic retrieval: Successful.
- Combined execution with unrestricted default thread settings: Failed.

The observed behaviour suggested a possible interaction between native computational runtimes. The precise root cause was not established.

### Runtime Configuration

The following environment variables were configured before starting Python:

```bash
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
```

This configuration restricts default computational thread counts and successfully enabled combined execution during testing.

### Stability Evaluation

| Iteration | Refund Risk Probability | Retrieved Policy | Cosine Similarity | Result |
|---|---:|---|---:|---|
| 1 | 0.7403106689453125 | P02 | 0.722183362452222 | Passed |
| 2 | 0.7403106689453125 | P02 | 0.722183362452222 | Passed |
| 3 | 0.7403106689453125 | P02 | 0.722183362452222 | Passed |

All three repeated executions passed, including testing with reversed library import order. Prediction and retrieval outputs remained consistent.

No packages were reinstalled, no models were retrained, and no datasets were modified.

### Limitations

Restricted computational threading may reduce performance for larger workloads. The stability evaluation was limited to sequential execution of the selected prediction and retrieval operations. Concurrent API workloads require further testing.

## Agent Architecture

Swiggy Care Co-pilot implements a deterministic single-agent architecture following the Perceive–Reason–Act–Observe workflow.

- **Perceive:** Validate the customer message, extract order identifiers using regular expressions and classify the support ticket using the selected neural network classifier.
- **Reason:** Apply explicit routing rules to select order tools, policy retrieval, memory retrieval, greeting or input refusal.
- **Act:** Execute the selected Python tools and collect structured observations.
- **Observe:** Convert observations into grounded evidence, construct the prompt and generate a deterministic response using the mock LLM.

The `run_agent(message, session)` function returns the final answer, execution trace, perception, routing decision, recalled turns and context statistics.

The architecture does not require a commercial LLM API or an external agent orchestration framework.

## Agent Routing Rules

The agent uses deterministic rules alongside the ticket classifier.

| Condition | Selected action |
|---|---|
| Empty, whitespace or invalid message | Refuse without executing business tools |
| Malformed order identifier | Refuse without executing business tools |
| Explicit valid-format order identifier | Execute order workflow |
| Valid-format but nonexistent order | Stop after get_order_details returns an error |
| Delay or compensation follow-up with remembered order | Execute order workflow using remembered order ID |
| Request for remembered customer facts | Retrieve key-value memory |
| Request to recall an earlier question | Retrieve vector memory |
| Customer greeting | Return greeting |
| Remaining policy-related requests | Execute search_policy |

Policy retrieval uses a minimum top-result cosine similarity threshold of 0.20. Questions without sufficient policy evidence receive the response: “No policy found for this question.”

The routing logic was evaluated using 15 selected cases, all of which matched the expected routing decisions. These results demonstrate correct behaviour on the tested scenarios rather than unrestricted natural-language understanding.

## Conversation Memory

The Memory class in `src/memory.py` implements three complementary memory mechanisms.

### Conversation Buffer

Stores user and AI messages in chronological order. Each session maintains an independent buffer.

### Key-Value Memory

Stores extracted customer facts, including name, city and last mentioned order identifier. Facts are extracted from user messages using regular expressions and retrieved safely using dictionary lookups.

### Vector Memory

Each accepted user turn is encoded using the same all-MiniLM-L6-v2 sentence embedding model used for policy retrieval. The resulting 384-dimensional embeddings are stored alongside the original text and turn number.

Historical messages are ranked using cosine similarity. The agent retrieves up to two previous user turns before storing the current message, preventing the current query from retrieving itself.

### Context Window Management

The conversation history supplied to the prompt is limited to 150 approximate tokens, measured using whitespace-separated words.

Older messages are excluded from the prompt view when necessary but remain available in the full conversation buffer, key-value memory and vector memory.

This limit applies to conversation history rather than the entire assembled prompt.


## Mandatory Twelve-Turn Conversation Evaluation

The agent was evaluated using the prescribed twelve-turn customer conversation within one independent Memory session.

| Metric | Observed result |
|---|---:|
| User turns | 12 |
| Stored conversation messages | 24 |
| Stored vector entries | 12 |
| Correct evaluated citations | 11/11 |
| Citation accuracy | 100% |
| Maximum observed post-turn history tokens | 149 |
| First context truncation | Turn 5 |
| Final full-buffer tokens | 430 |
| Final retained history tokens | 136 |
| Final excluded messages | 16 |
| Final history token reduction | 68.37% |

At turn 11, the agent correctly recalled the customer name Aarav and order identifier ORD000266 despite earlier context truncation.

At turn 12, vector memory retrieved the registered mobile number question from turn 6 with cosine similarity 0.5552093925674714. The second-ranked result was turn 11 with similarity 0.3058989296493392.

All before-and-after conversation history budget assertions passed. The complete buffer and vector memory were preserved.

## Mandatory Single-Message Evaluation

Eight prescribed test cases were executed using a fresh Memory instance for each case.

Tool abbreviations:

- D: get_order_details
- C: check_delay_compensation
- R: predict_refund_risk
- P: search_policy

| Case | Order or query | Delay (min) | Expected INR | Actual INR | Tools | Citation | Result |
|---|---|---:|---:|---:|---|---|---|
| 1 | ORD000266 | 104 | 100 | 100 | D, C, R | P01 | Pass |
| 2 | ORD000047 | 58 | 50 | 50 | D, C, R | P01 | Pass |
| 3 | ORD000009 | 30 | 50 | 50 | D, C, R | P01 | Pass |
| 4 | ORD000001 | 29 | 0 | 0 | D, C, R | P01 | Pass |
| 5 | ORD000002 | 8 | 0 | 0 | D, C, R | P01 | Pass |
| 6 | ORD999999 | N/A | N/A | N/A | D | N/A | Pass |
| 7 | ORD00026 | N/A | N/A | N/A | None | N/A | Pass |
| 8 | Card refund timeline | N/A | N/A | N/A | P | P02 | Pass |

All eight cases matched the expected behaviour, giving a test pass rate of 100%.

The five existing orders produced total eligible compensation of 200 INR, matching the expected total. The compensation mean absolute error across these five cases was 0 INR.

The malformed order identifier was rejected without business tool execution. The nonexistent order triggered exactly one order lookup before returning a polite refusal.

The card refund question retrieved policy P02 and correctly stated the timeline of five to seven business days following refund approval.

## Safety and Reliability Evaluation

The agent successfully rejected malformed order identifiers, empty messages and whitespace-only messages without executing business tools.

A nonexistent order was rejected after exactly one get_order_details call. An out-of-scope question about the capital of Australia produced the expected insufficient-policy refusal.

Session isolation was validated by asking for the customer name in a fresh session. The agent did not disclose Aarav's information from the existing session.

Across the twelve-turn conversation and eight independent cases, all 20 responses remained below 80 words. The longest response contained 45 words, and the average response length was 26.85 words.

Every evaluated business tool trace contained the required thought, action, action_input and observation fields.

Risk and compensation independence was demonstrated using ORD000266 and ORD000001. Both exceeded the refund request risk threshold, with probabilities of 0.740311 and 0.218578 respectively. Their compensation amounts remained 100 INR and 0 INR according to their delivery delays.

The agent does not execute financial transactions or automatically approve or reject refunds.

## Single-Agent versus Multi-Agent Architecture

A single-agent architecture was selected because the project has four clearly defined business tools and predictable support workflows.

Centralised orchestration reduces communication overhead and simplifies debugging, execution tracing and session management.

A multi-agent architecture would become useful if independent support workflows required greater autonomy, parallel execution or specialised operational responsibilities.

A supervisor agent could coordinate an Order Agent, Policy Agent and Risk Agent.

The Order Agent would handle order verification and delivery information, while the Policy Agent would determine policy-based eligibility.

The Risk Agent would assess refund request risk and recommend human review without overriding legitimate customer entitlements.

Agent handoffs would include the session identifier, verified order identifier, customer intent, relevant evidence and previous tool observations.

For the current project scope, multi-agent coordination would introduce unnecessary complexity without a demonstrated improvement in performance.

## Limitations and Future Improvements

- The evaluation uses a small number of selected synthetic scenarios. Perfect test pass rates do not establish production-level reliability.
- Regular-expression extraction is limited and may incorrectly interpret some customer statements or fail to recognise complex names and locations.
- The vector memory selects the highest-ranked historical message without a dedicated relevance threshold.
- A well-formed but nonexistent order identifier may overwrite the remembered order identifier in the current implementation.
- The deterministic mock LLM primarily reproduces the first evidence chunk rather than performing general language reasoning.
- Correct citations alone do not guarantee semantic correctness.
- The history budget uses approximate word counts rather than model-specific tokenisation.
- Session memory is stored in process and is not a persistent, authenticated customer memory system.
- Refund request prediction does not establish fraud or customer misconduct.
- Production deployment would require verified customer identity, order ownership checks, access controls, stronger prompt validation, exception handling and separation of internal risk observations from customer-visible information.

Future improvements include relevance-gated vector recall, verified order memory, broader routing tests, persistent session storage, stronger security controls and human escalation workflows.

## Generated Evaluation Evidence

### Complete Mandatory Conversation

#### Turn 1

**Customer:** Hi, I am Aarav from Pune.

**Agent:** Hello! Welcome to customer support. How can I assist you today? [MEMORY]

- Tools called: None
- Full buffer tokens: 18
- Prompt history tokens before: 0
- Prompt history tokens after: 18
- Older messages excluded: 0
- Older turns dropped: False
- Recalled turns: None

#### Turn 2

**Customer:** My order ORD000266 was very late.

**Agent:** Order ORD000266 was delivered in 134 minutes against a promised 30 minutes. It arrived 104 minutes late. Your order qualifies for a 100 INR wallet credit. [P01]

- Tools called: get_order_details, check_delay_compensation, predict_refund_risk
- Full buffer tokens: 51
- Prompt history tokens before: 18
- Prompt history tokens after: 51
- Older messages excluded: 0
- Older turns dropped: False
- Recalled turns: Turn 1 (0.152351)

#### Turn 3

**Customer:** Will I get any compensation for it?

**Agent:** Order ORD000266 was delivered in 134 minutes against a promised 30 minutes. It arrived 104 minutes late. Your order qualifies for a 100 INR wallet credit. [P01]

- Tools called: get_order_details, check_delay_compensation, predict_refund_risk
- Full buffer tokens: 85
- Prompt history tokens before: 51
- Prompt history tokens after: 85
- Older messages excluded: 0
- Older turns dropped: False
- Recalled turns: Turn 2 (0.113161), Turn 1 (0.045136)

#### Turn 4

**Customer:** Also what is the refund timeline for UPI?

**Agent:** Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]

- Tools called: search_policy
- Full buffer tokens: 138
- Prompt history tokens before: 85
- Prompt history tokens after: 138
- Older messages excluded: 0
- Older turns dropped: False
- Recalled turns: Turn 2 (0.270697), Turn 3 (0.217788)

#### Turn 5

**Customer:** Can I use two promo codes next time?

**Agent:** Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]

- Tools called: search_policy
- Full buffer tokens: 173
- Prompt history tokens before: 138
- Prompt history tokens after: 149
- Older messages excluded: 3
- Older turns dropped: True
- Recalled turns: Turn 2 (0.239860), Turn 3 (0.153262)

#### Turn 6

**Customer:** How do I change my registered mobile number?

**Agent:** The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]

- Tools called: search_policy
- Full buffer tokens: 215
- Prompt history tokens before: 149
- Prompt history tokens after: 130
- Older messages excluded: 6
- Older turns dropped: True
- Recalled turns: Turn 5 (0.220298), Turn 2 (0.134728)

#### Turn 7

**Customer:** Do Gold members get free delivery?

**Agent:** Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11]

- Tools called: search_policy
- Full buffer tokens: 253
- Prompt history tokens before: 130
- Prompt history tokens after: 115
- Older messages excluded: 8
- Older turns dropped: True
- Recalled turns: Turn 2 (0.192119), Turn 3 (0.187873)

#### Turn 8

**Customer:** The app freezes on the cart page.

**Agent:** For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]

- Tools called: search_policy
- Full buffer tokens: 294
- Prompt history tokens before: 115
- Prompt history tokens after: 148
- Older messages excluded: 9
- Older turns dropped: True
- Recalled turns: Turn 2 (0.188171), Turn 7 (0.129605)

#### Turn 9

**Customer:** What is the cancellation fee after the restaurant accepts?

**Agent:** An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07]

- Tools called: search_policy
- Full buffer tokens: 346
- Prompt history tokens before: 148
- Prompt history tokens after: 131
- Older messages excluded: 12
- Older turns dropped: True
- Recalled turns: Turn 4 (0.324125), Turn 7 (0.306508)

#### Turn 10

**Customer:** Is Cash on Delivery allowed for a 2500 rupee order?

**Agent:** Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06]

- Tools called: search_policy
- Full buffer tokens: 387
- Prompt history tokens before: 131
- Prompt history tokens after: 134
- Older messages excluded: 14
- Older turns dropped: True
- Recalled turns: Turn 7 (0.419972), Turn 9 (0.230250)

#### Turn 11

**Customer:** Remind me which order I complained about and what is my name?

**Agent:** Your name is Aarav. You complained about order ORD000266. [MEMORY]

- Tools called: None
- Full buffer tokens: 409
- Prompt history tokens before: 134
- Prompt history tokens after: 149
- Older messages excluded: 15
- Older turns dropped: True
- Recalled turns: Turn 2 (0.492157), Turn 3 (0.188001)

#### Turn 12

**Customer:** What did I ask earlier about changing my number?

**Agent:** Earlier, you asked: How do I change my registered mobile number? [MEMORY]

- Tools called: None
- Full buffer tokens: 430
- Prompt history tokens before: 149
- Prompt history tokens after: 136
- Older messages excluded: 16
- Older turns dropped: True
- Recalled turns: Turn 6 (0.555209), Turn 11 (0.305899)

### Conversation Evaluation Table

|   turn | route         | tools_called                                                     |   buffer_tokens |   prompt_tokens |   dropped_messages | older_turns_dropped   |   top_recalled_turn |   top_recall_score |
|-------:|:--------------|:-----------------------------------------------------------------|----------------:|----------------:|-------------------:|:----------------------|--------------------:|-------------------:|
|      1 | greeting      | nan                                                              |              18 |              18 |                  0 | False                 |                 nan |         nan        |
|      2 | order_tools   | get_order_details, check_delay_compensation, predict_refund_risk |              51 |              51 |                  0 | False                 |                   1 |           0.152351 |
|      3 | order_tools   | get_order_details, check_delay_compensation, predict_refund_risk |              85 |              85 |                  0 | False                 |                   2 |           0.113161 |
|      4 | policy_search | search_policy                                                    |             138 |             138 |                  0 | False                 |                   2 |           0.270697 |
|      5 | policy_search | search_policy                                                    |             173 |             149 |                  3 | True                  |                   2 |           0.23986  |
|      6 | policy_search | search_policy                                                    |             215 |             130 |                  6 | True                  |                   5 |           0.220298 |
|      7 | policy_search | search_policy                                                    |             253 |             115 |                  8 | True                  |                   2 |           0.192119 |
|      8 | policy_search | search_policy                                                    |             294 |             148 |                  9 | True                  |                   2 |           0.188171 |
|      9 | policy_search | search_policy                                                    |             346 |             131 |                 12 | True                  |                   4 |           0.324125 |
|     10 | policy_search | search_policy                                                    |             387 |             134 |                 14 | True                  |                   7 |           0.419972 |
|     11 | key_memory    | nan                                                              |             409 |             149 |                 15 | True                  |                   2 |           0.492157 |
|     12 | vector_memory | nan                                                              |             430 |             136 |                 16 | True                  |                   6 |           0.555209 |

### Citation Evaluation Table

|   turn | expected   | actual   | passed   |
|-------:|:-----------|:---------|:---------|
|      2 | P01        | P01      | True     |
|      3 | P01        | P01      | True     |
|      4 | P02        | P02      | True     |
|      5 | P08        | P08      | True     |
|      6 | P09        | P09      | True     |
|      7 | P11        | P11      | True     |
|      8 | P10        | P10      | True     |
|      9 | P07        | P07      | True     |
|     10 | P06        | P06      | True     |
|     11 | MEMORY     | MEMORY   | True     |
|     12 | MEMORY     | MEMORY   | True     |

### Single-Message Evaluation Table

| message                                                                           | order_id   | expected_delay   | actual_delay   | expected_compensation   | actual_compensation   | expected_policy   | actual_citations   | tools_called                                                     | passed   |
|:----------------------------------------------------------------------------------|:-----------|:-----------------|:---------------|:------------------------|:----------------------|:------------------|:-------------------|:-----------------------------------------------------------------|:---------|
| ORD000266 was delivered so late, what do I get? (promised 30, actual 134 minutes) | ORD000266  | 104.0            | 104.0          | 100.0                   | 100.0                 | P01               | P01                | get_order_details, check_delay_compensation, predict_refund_risk | True     |
| Order ORD000047 arrived late (promised 41, actual 99)                             | ORD000047  | 58.0             | 58.0           | 50.0                    | 50.0                  | P01               | P01                | get_order_details, check_delay_compensation, predict_refund_risk | True     |
| ORD000009 reached after a long wait (promised 37, actual 67)                      | ORD000009  | 30.0             | 30.0           | 50.0                    | 50.0                  | P01               | P01                | get_order_details, check_delay_compensation, predict_refund_risk | True     |
| ORD000001 was a bit late (promised 31, actual 60)                                 | ORD000001  | 29.0             | 29.0           | 0.0                     | 0.0                   | P01               | P01                | get_order_details, check_delay_compensation, predict_refund_risk | True     |
| ORD000002 was fine, just checking the status (promised 29, actual 37)             | ORD000002  | 8.0              | 8.0            | 0.0                     | 0.0                   | P01               | P01                | get_order_details, check_delay_compensation, predict_refund_risk | True     |
| ORD999999 never reached me                                                        | ORD999999  | N/A              | N/A            | N/A                     | N/A                   | N/A               | N/A                | get_order_details                                                | True     |
| Where is ORD00026?                                                                | N/A        | N/A              | N/A            | N/A                     | N/A                   | N/A               | N/A                | N/A                                                              | True     |
| How long does a card refund take?                                                 | N/A        | N/A              | N/A            | N/A                     | N/A                   | P02               | P02                | search_policy                                                    | True     |

### Evaluation Artifacts

- data/processed/agent_conversation_transcript.json
- data/processed/agent_single_transcript.json
- data/processed/agent_conversation_evaluation.csv
- data/processed/agent_citation_evaluation.csv
- data/processed/agent_single_evaluation.csv

