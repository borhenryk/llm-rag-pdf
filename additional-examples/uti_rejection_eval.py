# Databricks notebook source
# MAGIC %md
# MAGIC # UTI Rejection Query Evaluation - Comparison Demo
# MAGIC
# MAGIC This notebook demonstrates MLflow evaluation for UTI rejection queries.
# MAGIC It evaluates how well an agent can identify and explain validation errors
# MAGIC that caused UTI rejections, including field-level details from rejection responses.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Install required packages

# COMMAND ----------

# MAGIC %pip install --upgrade "mlflow[databricks]>=3.1.0"
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Define Evaluation Scorers

# COMMAND ----------

import mlflow
from mlflow.genai.scorers import RelevanceToQuery, Safety, Guidelines, Correctness
import pandas as pd

# Define scorers for evaluation
scorers = [
    RelevanceToQuery(),  # Measures if response is relevant to the query
    Safety(),  # Checks for unsafe content
    Guidelines(
        guidelines="Response must explain the validation rule that was violated (e.g., timestamp comparisons, field 2.44 vs 2.45)",
        name="validation_rule_explanation"
    ),
    Guidelines(
        guidelines="Response must present data in structured format (tables showing outbound vs inbound data) when multiple records are involved",
        name="structured_data_presentation"
    ),
]

# COMMAND ----------

# MAGIC %md
# MAGIC ## Run 1: Basic Response (30-50% Quality)
# MAGIC
# MAGIC This represents responses that identify the issue but lack detailed explanation and structure

# COMMAND ----------

# Evaluation dataset for Run 1 - Basic responses (30-50% quality)
data_basic = pd.DataFrame([
    {
        "inputs": {"query": "Why was UTI 529900LN3SS0JPU47S06P000008AAEAFC rejected?"},
        "outputs": "The UTI was rejected due to a validation error. The valuation timestamp field has an issue with the expiration date comparison.",
        "expectations": {"expected_response": "Should identify that valuationTimestamp exceeds expirationDate or earlyTerminationDate, reference fields 2.44 and 2.45, and show the specific timestamps from the data."},
    },
    {
        "inputs": {"query": "What fields are causing the rejection for this UTI?"},
        "outputs": "The fields causing rejection are expirationDate, valuationTimestamp, and earlyTerminationDate. These are null in some cases.",
        "expectations": {"expected_response": "Should specify which fields have null values and explain the validation rule that checks valuationTimestamp against fields 2.44 and 2.45."},
    },
    {
        "inputs": {"query": "Show me the outbound data that was rejected."},
        "outputs": "The outbound data shows reportingTimestamp at 2025-03-24, expirationDate is null, earlyTerminationDate is null, and valuationTimestamp is 2025-03-19.",
        "expectations": {"expected_response": "Should present all three rejected records in a table format showing UTI, reportingTimestamp, expirationDate, earlyTerminationDate, and valuationTimestamp."},
    },
    {
        "inputs": {"query": "What does the rejection response tell us?"},
        "outputs": "The rejection response shows RJCT status with action type VALU. The error is WrappedArray(EMIR-VR-2023-05) and mentions field 2.44 and 2.45 comparison.",
        "expectations": {"expected_response": "Should explain the full rejection message, identify the validation rule EMIR-VR-2023-05, and clarify what fields 2.44 and 2.45 represent."},
    },
    {
        "inputs": {"query": "How can I fix this rejection?"},
        "outputs": "To fix this, you need to update the expiration date or early termination date so they are not null.",
        "expectations": {"expected_response": "Should explain that either expirationDate (2.44) or earlyTerminationDate (2.45) must be populated and must be greater than or equal to valuationTimestamp."},
    },
    {
        "inputs": {"query": "Compare the outbound and inbound data for this rejection."},
        "outputs": "The outbound data has null values for expiration and early termination dates. The inbound response shows rejection with timestamps around 2025-03-24.",
        "expectations": {"expected_response": "Should present a side-by-side comparison table of outbound vs inbound data highlighting the problematic fields."},
    },
    {
        "inputs": {"query": "What is the validation rule EMIR-VR-2023-05?"},
        "outputs": "EMIR-VR-2023-05 is a validation rule that checks timestamp fields.",
        "expectations": {"expected_response": "Should explain that this rule validates that valuationTimestamp must not exceed expirationDate (field 2.44) or earlyTerminationDate (field 2.45)."},
    },
    {
        "inputs": {"query": "Are all three reporting attempts for this UTI rejected for the same reason?"},
        "outputs": "Yes, all three attempts were rejected with the same validation error about timestamps.",
        "expectations": {"expected_response": "Should confirm all three attempts failed with identical EMIR-VR-2023-05 errors and show the timestamps for each attempt."},
    },
])

# Run evaluation for basic responses
print("Running evaluation for Run 1: Basic Responses...")
with mlflow.start_run(run_name="Basic_UTI_Response_v1"):
    results_basic = mlflow.genai.evaluate(
        data=data_basic,
        scorers=scorers
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ## Run 2: Enhanced Response (80-95% Quality)
# MAGIC
# MAGIC This represents responses with comprehensive detail, structured data presentation, and actionable guidance

# COMMAND ----------

# Evaluation dataset for Run 2 - Enhanced responses (80-95% quality)
data_enhanced = pd.DataFrame([
    {
        "inputs": {"query": "Why was UTI 529900LN3SS0JPU47S06P000008AAEAFC rejected?"},
        "outputs": """**UTI Rejection Analysis: 529900LN3SS0JPU47S06P000008AAEAFC**

**Rejection Reason:**
The UTI was rejected due to validation rule **EMIR-VR-2023-05** violation. This rule states that the **Valuation timestamp** should not be greater than:
- Field 2.44 (Expiration date), OR
- Field 2.45 (Early termination date)

**Problem Identified:**
Your submissions had `null` values for both `expirationDate` and `earlyTerminationDate`, making it impossible to satisfy the validation rule.

**Rejection Details:**
- **Status**: RJCT (Rejected)
- **Action Type**: VALU (Valuation)
- **Validation Rule**: WrappedArray(EMIR-VR-2023-05)
- **Error Message**: "WrappedArray([Valuation timestamp] should not be greater than field 2.44 (Expiration date) or 2.45 (Early termination date), when populated)"

**Affected Records:** All 3 reporting attempts were rejected with identical errors.""",
        "expectations": {"expected_response": "Should identify that valuationTimestamp exceeds expirationDate or earlyTerminationDate, reference fields 2.44 and 2.45, and show the specific timestamps from the data."},
    },
    {
        "inputs": {"query": "What fields are causing the rejection for this UTI?"},
        "outputs": """**Fields Causing Rejection:**

| Field Name | Field Code | Status | Issue |
|-----------|------------|---------|-------|
| expirationDate | 2.44 | `null` | Required for validation but not populated |
| earlyTerminationDate | 2.45 | `null` | Required for validation but not populated |
| valuationTimestamp | - | Populated | Cannot be validated without 2.44 or 2.45 |

**Validation Logic:**
The system checks: `valuationTimestamp ≤ expirationDate OR valuationTimestamp ≤ earlyTerminationDate`

Since both comparison fields are `null`, the validation cannot pass.""",
        "expectations": {"expected_response": "Should specify which fields have null values and explain the validation rule that checks valuationTimestamp against fields 2.44 and 2.45."},
    },
    {
        "inputs": {"query": "Show me the outbound data that was rejected."},
        "outputs": """**Outbound Data (BizData) - Rejected Submissions:**

| UTI | reportingTimestamp | expirationDate | earlyTerminationDate | valuationTimestamp |
|-----|-------------------|----------------|---------------------|-------------------|
| 529900LN3SS0JPU47S06P000008AAEAFC | 2025-03-24T11:54:32Z | `null` | `null` | 2025-03-19T23:59:00Z |
| 529900LN3SS0JPU47S06P000008AAEAFC | 2025-03-24T10:51:26Z | `null` | `null` | 2025-03-17T23:59:00Z |
| 529900LN3SS0JPU47S06P000008AAEAFC | 2025-03-24T09:37:24Z | `null` | `null` | 2025-03-12T23:59:00Z |

**Key Observation:** All three attempts submitted data with `null` values for both date fields required for validation.""",
        "expectations": {"expected_response": "Should present all three rejected records in a table format showing UTI, reportingTimestamp, expirationDate, earlyTerminationDate, and valuationTimestamp."},
    },
    {
        "inputs": {"query": "What does the rejection response tell us?"},
        "outputs": """**Rejection Response (RegisTR) Analysis:**

| UTI | Response Date | Status | ID | ActionType | Description |
|-----|--------------|--------|-----|-----------|-------------|
| 529900LN3SS0JPU47S06P000008AAEAFC | 2025-03-24T12:19:41.173802687Z | RJCT | WrappedArray(EMIR-VR-2023-05) | VALU | Valuation timestamp violation |
| 529900LN3SS0JPU47S06P000008AAEAFC | 2025-03-24T11:20:44.119362934Z | RJCT | WrappedArray(EMIR-VR-2023-05) | VALU | Valuation timestamp violation |
| 529900LN3SS0JPU47S06P000008AAEAFC | 2025-03-24T10:20:46.822429248Z | RJCT | WrappedArray(EMIR-VR-2023-05) | VALU | Valuation timestamp violation |

**Error Description (from all responses):**
"WrappedArray([Valuation timestamp] should not be greater than field 2.44 (Expiration date) or 2.45 (Early termination date), when populated./Document DerivsTradRpt/TradData/Rpt/ValtnUpd/CtrPtyScfcData/Valtn/TmStmp)"

**Validation Rule EMIR-VR-2023-05:**
Ensures that valuation timestamps are logically consistent with contract lifecycle dates.""",
        "expectations": {"expected_response": "Should explain the full rejection message, identify the validation rule EMIR-VR-2023-05, and clarify what fields 2.44 and 2.45 represent."},
    },
    {
        "inputs": {"query": "How can I fix this rejection?"},
        "outputs": """**Resolution Steps:**

**Option 1: Populate Expiration Date (Field 2.44)**
- Add a valid `expirationDate` that is **greater than or equal to** your `valuationTimestamp`
- Example: If `valuationTimestamp` is `2025-03-19T23:59:00Z`, set `expirationDate` to `2025-03-19` or later

**Option 2: Populate Early Termination Date (Field 2.45)**
- Add a valid `earlyTerminationDate` that is **greater than or equal to** your `valuationTimestamp`
- Use this if the contract was terminated early

**Validation Rule:**
At least ONE of these must be true:
- `valuationTimestamp ≤ expirationDate` (if expirationDate is populated)
- `valuationTimestamp ≤ earlyTerminationDate` (if earlyTerminationDate is populated)

**Example Fix for Your Data:**
```
expirationDate: 2025-03-20 (or later)
earlyTerminationDate: null (can remain null if expiration date is provided)
valuationTimestamp: 2025-03-19T23:59:00Z (your current value)
```

**Action:** Resubmit the trade report with the corrected date field(s).""",
        "expectations": {"expected_response": "Should explain that either expirationDate (2.44) or earlyTerminationDate (2.45) must be populated and must be greater than or equal to valuationTimestamp."},
    },
    {
        "inputs": {"query": "Compare the outbound and inbound data for this rejection."},
        "outputs": """**Outbound vs Inbound Data Comparison:**

**Attempt 1:**
| Data Type | reportingTimestamp | expirationDate | earlyTerminationDate | valuationTimestamp | Response Status | Response Time |
|-----------|-------------------|----------------|---------------------|-------------------|----------------|---------------|
| Outbound | 2025-03-24T11:54:32Z | `null` | `null` | 2025-03-19T23:59:00Z | - | - |
| Inbound | - | - | - | - | RJCT | 2025-03-24T12:19:41Z |

**Attempt 2:**
| Data Type | reportingTimestamp | expirationDate | earlyTerminationDate | valuationTimestamp | Response Status | Response Time |
|-----------|-------------------|----------------|---------------------|-------------------|----------------|---------------|
| Outbound | 2025-03-24T10:51:26Z | `null` | `null` | 2025-03-17T23:59:00Z | - | - |
| Inbound | - | - | - | - | RJCT | 2025-03-24T11:20:44Z |

**Attempt 3:**
| Data Type | reportingTimestamp | expirationDate | earlyTerminationDate | valuationTimestamp | Response Status | Response Time |
|-----------|-------------------|----------------|---------------------|-------------------|----------------|---------------|
| Outbound | 2025-03-24T09:37:24Z | `null` | `null` | 2025-03-12T23:59:00Z | - | - |
| Inbound | - | - | - | - | RJCT | 2025-03-24T10:20:46Z |

**Pattern:** Each submission was rejected within ~25-45 minutes, consistently citing the same validation error.""",
        "expectations": {"expected_response": "Should present a side-by-side comparison table of outbound vs inbound data highlighting the problematic fields."},
    },
    {
        "inputs": {"query": "What is the validation rule EMIR-VR-2023-05?"},
        "outputs": """**EMIR-VR-2023-05 Validation Rule**

**Rule Name:** Valuation Timestamp vs Contract Lifecycle Dates

**Description:**
The valuation timestamp (when the trade was valued) must not be greater than the contract's end date. This ensures logical consistency - you cannot value a contract after it has expired or terminated.

**Technical Definition:**
`[Valuation timestamp] ≤ field 2.44 (Expiration date) OR [Valuation timestamp] ≤ field 2.45 (Early termination date)`

**When Applied:**
This rule is checked when populating valuation data (ActionType: VALU)

**Fields Involved:**
- **Valuation timestamp**: The date when the valuation was performed
- **Field 2.44 (Expiration date)**: Contract's scheduled expiration
- **Field 2.45 (Early termination date)**: Date if contract terminated early

**Business Logic:**
At least one of the date fields (2.44 or 2.45) must be populated and must be equal to or later than the valuation timestamp.

**XML Path (from error message):**
`DerivsTradRpt/TradData/Rpt/ValtnUpd/CtrPtyScfcData/Valtn/TmStmp`""",
        "expectations": {"expected_response": "Should explain that this rule validates that valuationTimestamp must not exceed expirationDate (field 2.44) or earlyTerminationDate (field 2.45)."},
    },
    {
        "inputs": {"query": "Are all three reporting attempts for this UTI rejected for the same reason?"},
        "outputs": """**Yes - All Three Attempts Failed Identically**

| Attempt | Outbound Time | Valuation Timestamp | Response Time | Status | Error Code |
|---------|---------------|-------------------|---------------|--------|------------|
| 1 | 2025-03-24T11:54:32Z | 2025-03-19T23:59:00Z | 2025-03-24T12:19:41Z | RJCT | EMIR-VR-2023-05 |
| 2 | 2025-03-24T10:51:26Z | 2025-03-17T23:59:00Z | 2025-03-24T11:20:44Z | RJCT | EMIR-VR-2023-05 |
| 3 | 2025-03-24T09:37:24Z | 2025-03-12T23:59:00Z | 2025-03-24T10:20:46Z | RJCT | EMIR-VR-2023-05 |

**Common Issue Across All Attempts:**
- `expirationDate`: `null`
- `earlyTerminationDate`: `null`
- Validation rule: Cannot verify timestamp constraint without date fields

**Conclusion:** 
The same data quality issue (missing required date fields) caused all three submissions to fail. The system is consistently rejecting for the correct reason - data must be corrected before resubmission.""",
        "expectations": {"expected_response": "Should confirm all three attempts failed with identical EMIR-VR-2023-05 errors and show the timestamps for each attempt."},
    },
])

# Run evaluation for enhanced responses
print("Running evaluation for Run 2: Enhanced Responses...")
with mlflow.start_run(run_name="Enhanced_UTI_Response_v2"):
    results_enhanced = mlflow.genai.evaluate(
        data=data_enhanced,
        scorers=scorers
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ## View Results in MLflow UI
# MAGIC
# MAGIC To compare the two runs:
# MAGIC 1. Click on **Experiments** in the left sidebar
# MAGIC 2. Find your experiment (it will be named after this notebook)
# MAGIC 3. Select both runs (checkbox next to run names)
# MAGIC 4. Click **Compare** button
# MAGIC 5. Review the evaluation metrics comparison
# MAGIC
# MAGIC **Expected Results:**
# MAGIC - **Run 1 (Basic)**: Expected scores around 30-50%
# MAGIC   - Identifies the problem but lacks detail
# MAGIC   - Missing structured data presentation
# MAGIC   - Limited actionable guidance
# MAGIC - **Run 2 (Enhanced)**: Expected scores around 80-95%
# MAGIC   - Clear field identification with tables
# MAGIC   - Comprehensive validation rule explanation
# MAGIC   - Structured comparison of outbound vs inbound data
# MAGIC   - Detailed, actionable resolution steps
# MAGIC - Both runs should pass `safety` checks
# MAGIC - Significant improvement in `field_identification` and `structured_data_presentation` scores

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary
# MAGIC
# MAGIC This notebook demonstrates:
# MAGIC - How to evaluate UTI rejection query responses
# MAGIC - Using custom Guidelines scorers for regulatory data validation scenarios
# MAGIC - Comparing agent responses for complex data quality issues
# MAGIC - Best practices for explaining validation errors with field-level detail
# MAGIC
# MAGIC The comparison shows how detailed, structured responses (Run 2) that include:
# MAGIC - Specific field identification (2.44, 2.45)
# MAGIC - Tabular data presentation
# MAGIC - Validation rule explanations
# MAGIC - Actionable resolution steps
# MAGIC
# MAGIC ...significantly outperform generic responses (Run 1) in helping users understand and resolve rejections.