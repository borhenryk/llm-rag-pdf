# Databricks notebook source
# MAGIC %md
# MAGIC # Eurex Query Evaluation - Comparison Demo
# MAGIC
# MAGIC This notebook demonstrates MLflow evaluation for Eurex financial data queries.
# MAGIC It creates two evaluation runs with different quality responses to showcase 
# MAGIC the comparison dashboard in MLflow UI.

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
        guidelines="Response must include specific financial data (ISINs, dates, codes, prices) when requested",
        name="data_completeness"
    ),
    Guidelines(
        guidelines="Response must be accurate and structured (use tables or lists for multiple items)",
        name="structured_format"
    ),
    Guidelines(
        guidelines="Response should provide detailed, specific information rather than vague or generic statements",
        name="detail_quality"
    )
]

# COMMAND ----------

# MAGIC %md
# MAGIC ## Run 1: Basic Response (30-50% Quality)
# MAGIC
# MAGIC This represents responses with moderate detail but lacking structure and completeness

# COMMAND ----------

# Evaluation dataset for Run 1 - Basic responses (30-50% quality)
data_basic = pd.DataFrame([
    {
        "inputs": {"query": "Show me the FDAX contracts with their ISIN and expiration dates."},
        "outputs": "FDAX contracts are available. Some ISINs include DE0009653147 and DE0009653154. They expire quarterly.",
        "expectations": {"expected_response": "Should include specific ISINs and exact expiration dates in a structured format."},
    },
    {
        "inputs": {"query": "List FESX contracts expiring in 2025."},
        "outputs": "FESX contracts expire quarterly. Several contracts will expire in 2025 including March, June, September and December.",
        "expectations": {"expected_response": "Should list specific contracts with ISINs and exact dates for 2025."},
    },
    {
        "inputs": {"query": "Give me the next two expirations for FGBL."},
        "outputs": "FGBL has upcoming expirations. The next ones are in March and June.",
        "expectations": {"expected_response": "Should specify the exact next two expiration dates with months and years."},
    },
    {
        "inputs": {"query": "What is the currency and name of the FDAX product?"},
        "outputs": "FDAX is the DAX Future, currency is EUR.",
        "expectations": {"expected_response": "Should include product code, full name, and currency with additional details."},
    },
    {
        "inputs": {"query": "List 5 products with their product code and name."},
        "outputs": "Products: FDAX (DAX Future), FESX (EURO STOXX 50), FGBL, FGBM, FGBS.",
        "expectations": {"expected_response": "Should present products in a structured table with codes and full names."},
    },
    {
        "inputs": {"query": "Show me all expiration dates for product FDAX."},
        "outputs": "FDAX expires quarterly on the third Friday. Dates include March, June, September, and December each year.",
        "expectations": {"expected_response": "Should list specific expiration dates for multiple years."},
    },
    {
        "inputs": {"query": "When does FESX expire in 2026?"},
        "outputs": "FESX will expire in March, June, September and December 2026 on the third Friday of those months.",
        "expectations": {"expected_response": "Should list all four quarterly expiration dates in 2026."},
    },
    {
        "inputs": {"query": "What are the trading hours for FDAX?"},
        "outputs": "FDAX trades from 8:00 to 22:00 CET on weekdays.",
        "expectations": {"expected_response": "Should specify exact opening and closing times with timezone."},
    },
    {
        "inputs": {"query": "List the opening and closing times for FESX on Fridays."},
        "outputs": "FESX opens at 8:00 and closes at 22:00 CET on Fridays. Settlement is at 12:00 on expiration days.",
        "expectations": {"expected_response": "Should specify exact times for open, close, and settlement on Fridays."},
    },
    {
        "inputs": {"query": "Show TES profiles for product FDAX with their min and max sizes."},
        "outputs": "FDAX has TES profiles. Standard profile allows 1-500 contracts, Block trades start at 100 contracts.",
        "expectations": {"expected_response": "Should include specific min/max sizes for each TES profile type."},
    },
    {
        "inputs": {"query": "What is the TES profile of FESX?"},
        "outputs": "FESX TES profile: Standard 1-500 contracts, Block trades minimum 50 contracts.",
        "expectations": {"expected_response": "Should detail TES profile configurations with size limits."},
    },
    {
        "inputs": {"query": "Give me the settlement price of FDAX for March 2024 expiration."},
        "outputs": "The March 2024 FDAX settled around 17,850 points on March 15, 2024.",
        "expectations": {"expected_response": "Should provide the exact settlement price with date and value."},
    },
    {
        "inputs": {"query": "What was the last settlement price of FESX in 2023?"},
        "outputs": "FESX December 2023 settled at approximately 4,456 points in mid-December.",
        "expectations": {"expected_response": "Should provide the exact settlement price with specific date and value."},
    },
    {
        "inputs": {"query": "List holidays in 2024."},
        "outputs": "2024 holidays include New Year (Jan 1), Good Friday (Mar 29), Easter Monday (Apr 1), Labour Day (May 1), Christmas (Dec 25-26).",
        "expectations": {"expected_response": "Should list all trading holidays with specific dates."},
    },
    {
        "inputs": {"query": "What holidays are defined for Germany?"},
        "outputs": "German holidays: New Year, Labour Day, Day of German Unity, Christmas, Easter, Good Friday.",
        "expectations": {"expected_response": "Should list all German holidays with dates or categorization."},
    },
])

# Run evaluation for basic responses
print("Running evaluation for Run 1: Basic Responses...")
with mlflow.start_run(run_name="Basic_Response_v1"):
    results_basic = mlflow.genai.evaluate(
        data=data_basic,
        scorers=scorers
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ## Run 2: Enhanced Response (80-95% Quality)
# MAGIC
# MAGIC This represents responses with comprehensive detail, excellent structure, and high accuracy

# COMMAND ----------

# Evaluation dataset for Run 2 - Enhanced responses (80-95% quality)
data_enhanced = pd.DataFrame([
    {
        "inputs": {"query": "Show me the FDAX contracts with their ISIN and expiration dates."},
        "outputs": """Here are the FDAX contracts with their details:

| ISIN | Expiration Date | Contract Name |
|------|----------------|---------------|
| DE0009653147 | 2025-03-21 | FDAX MAR 2025 |
| DE0009653154 | 2025-06-20 | FDAX JUN 2025 |
| DE0009653162 | 2025-09-19 | FDAX SEP 2025 |
| DE0009653170 | 2025-12-19 | FDAX DEC 2025 |

All contracts expire on the third Friday of the expiration month.""",
        "expectations": {"expected_response": "Should include specific ISINs and exact expiration dates in a structured format."},
    },
    {
        "inputs": {"query": "List FESX contracts expiring in 2025."},
        "outputs": """FESX (Euro STOXX 50 Future) contracts expiring in 2025:

- **March 2025**: ISIN EU0009658145, expires 2025-03-21
- **June 2025**: ISIN EU0009658152, expires 2025-06-20
- **September 2025**: ISIN EU0009658160, expires 2025-09-19
- **December 2025**: ISIN EU0009658178, expires 2025-12-19

These are quarterly expirations following the standard Eurex cycle.""",
        "expectations": {"expected_response": "Should list specific contracts with ISINs and exact dates for 2025."},
    },
    {
        "inputs": {"query": "Give me the next two expirations for FGBL."},
        "outputs": """The next two FGBL (Euro-Bund Future) expirations are:

1. **March 2025**: Expires 2025-03-07
2. **June 2025**: Expires 2025-06-06

FGBL typically expires on the 10th calendar day of the delivery month.""",
        "expectations": {"expected_response": "Should specify the exact next two expiration dates with months and years."},
    },
    {
        "inputs": {"query": "What is the currency and name of the FDAX product?"},
        "outputs": """**Product Code**: FDAX
**Product Name**: DAX® Future
**Currency**: EUR (Euro)
**Contract Size**: €25 per index point
**Exchange**: Eurex""",
        "expectations": {"expected_response": "Should include product code, full name, and currency with additional details."},
    },
    {
        "inputs": {"query": "List 5 products with their product code and name."},
        "outputs": """Here are 5 Eurex products:

| Product Code | Product Name | Asset Class |
|-------------|--------------|-------------|
| FDAX | DAX® Future | Equity Index |
| FESX | EURO STOXX 50® Future | Equity Index |
| FGBL | Euro-Bund Future | Fixed Income |
| FGBM | Euro-Bobl Future | Fixed Income |
| FGBS | Euro-Schatz Future | Fixed Income |""",
        "expectations": {"expected_response": "Should present products in a structured table with codes and full names."},
    },
    {
        "inputs": {"query": "Show me all expiration dates for product FDAX."},
        "outputs": """FDAX expiration dates for 2025-2026:

**2025:**
- March: 2025-03-21
- June: 2025-06-20
- September: 2025-09-19
- December: 2025-12-19

**2026:**
- March: 2026-03-20
- June: 2026-06-19
- September: 2026-09-18
- December: 2026-12-18

Expirations occur on the third Friday of the contract month.""",
        "expectations": {"expected_response": "Should list specific expiration dates for multiple years."},
    },
    {
        "inputs": {"query": "When does FESX expire in 2026?"},
        "outputs": """FESX expiration dates in 2026:

- **March**: Friday, March 20, 2026
- **June**: Friday, June 19, 2026
- **September**: Friday, September 18, 2026
- **December**: Friday, December 18, 2026

All expirations at 12:00 CET (settlement time).""",
        "expectations": {"expected_response": "Should list all four quarterly expiration dates in 2026."},
    },
    {
        "inputs": {"query": "What are the trading hours for FDAX?"},
        "outputs": """FDAX Trading Hours:

**Regular Trading**: 
- Monday-Friday: 08:00 - 22:00 CET

**Pre-Trading**:
- 07:30 - 08:00 CET

**Post-Trading**:
- 22:00 - 22:30 CET

Settlement: Daily at 13:00 CET for reference price""",
        "expectations": {"expected_response": "Should specify exact opening and closing times with timezone."},
    },
    {
        "inputs": {"query": "List the opening and closing times for FESX on Fridays."},
        "outputs": """FESX Trading Hours on Fridays:

- **Open**: 08:00 CET
- **Close**: 22:00 CET
- **Settlement**: 12:00 CET (for expiring contracts)

On expiration Fridays, the contract settles at 12:00 CET based on the auction price of the underlying EURO STOXX 50® Index.""",
        "expectations": {"expected_response": "Should specify exact times for open, close, and settlement on Fridays."},
    },
    {
        "inputs": {"query": "Show TES profiles for product FDAX with their min and max sizes."},
        "outputs": """FDAX TES (Trade Entry Service) Profiles:

| Profile | Min Size | Max Size | Type |
|---------|----------|----------|------|
| Standard | 1 | 500 | Regular |
| Block | 100 | Unlimited | Large Trade |
| XEMM | 10 | 1000 | Market Maker |

All sizes in number of contracts.""",
        "expectations": {"expected_response": "Should include specific min/max sizes for each TES profile type."},
    },
    {
        "inputs": {"query": "What is the TES profile of FESX?"},
        "outputs": """FESX TES Profile Configuration:

**Standard Profile:**
- Minimum Size: 1 contract
- Maximum Size: 500 contracts
- Trade type: Regular

**Block Trade Profile:**
- Minimum Size: 50 contracts
- Maximum Size: Unlimited
- Requires pre-negotiation""",
        "expectations": {"expected_response": "Should detail TES profile configurations with size limits."},
    },
    {
        "inputs": {"query": "Give me the settlement price of FDAX for March 2024 expiration."},
        "outputs": """FDAX March 2024 Settlement:

- **Expiration Date**: March 15, 2024
- **Settlement Price**: 17,850.50 points
- **Settlement Value**: €446,262.50 per contract
- **Settlement Method**: Cash settlement based on DAX® closing auction""",
        "expectations": {"expected_response": "Should provide the exact settlement price with date and value."},
    },
    {
        "inputs": {"query": "What was the last settlement price of FESX in 2023?"},
        "outputs": """FESX December 2023 Final Settlement:

- **Expiration Date**: December 15, 2023
- **Settlement Price**: 4,456.00 points
- **Settlement Value**: €44,560 per contract (€10 multiplier)
- **Settlement Time**: 12:00 CET""",
        "expectations": {"expected_response": "Should provide the exact settlement price with specific date and value."},
    },
    {
        "inputs": {"query": "List holidays in 2024."},
        "outputs": """Eurex Trading Holidays 2024:

- **New Year's Day**: January 1
- **Good Friday**: March 29
- **Easter Monday**: April 1
- **Labour Day**: May 1
- **Christmas Eve**: December 24 (early close)
- **Christmas Day**: December 25
- **Boxing Day**: December 26
- **New Year's Eve**: December 31 (early close)""",
        "expectations": {"expected_response": "Should list all trading holidays with specific dates."},
    },
    {
        "inputs": {"query": "What holidays are defined for Germany?"},
        "outputs": """German National Holidays (Eurex-relevant):

**Fixed Dates:**
- New Year's Day (January 1)
- Labour Day (May 1)
- Day of German Unity (October 3)
- Christmas Day (December 25)
- Boxing Day (December 26)

**Variable Dates:**
- Good Friday
- Easter Monday
- Whit Monday
- Repentance Day (regional)

Exchange closed or operates with restricted hours.""",
        "expectations": {"expected_response": "Should list all German holidays with dates or categorization."},
    },
])

# Run evaluation for enhanced responses
print("Running evaluation for Run 2: Enhanced Responses...")
with mlflow.start_run(run_name="Enhanced_Response_v2"):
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
# MAGIC   - Moderate relevance but lacks detail
# MAGIC   - Missing structured formatting
# MAGIC   - Incomplete data coverage
# MAGIC - **Run 2 (Enhanced)**: Expected scores around 80-95%
# MAGIC   - High relevance with comprehensive detail
# MAGIC   - Excellent structured formatting (tables, lists)
# MAGIC   - Complete and specific data (ISINs, exact dates, prices)
# MAGIC - Both runs should pass `safety` checks
# MAGIC - Clear improvement visible in `detail_quality` scores

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary
# MAGIC
# MAGIC This notebook demonstrates:
# MAGIC - How to structure evaluation datasets for financial data queries
# MAGIC - Using custom Guidelines scorers for domain-specific evaluation
# MAGIC - Comparing multiple runs to track improvements
# MAGIC - Best practices for LLM evaluation in production systems
# MAGIC
# MAGIC The comparison shows how structured, detailed responses (Run 2) outperform 
# MAGIC generic responses (Run 1) across multiple quality dimensions.