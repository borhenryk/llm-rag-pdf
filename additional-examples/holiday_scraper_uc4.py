# Databricks notebook source
# MAGIC %md
# MAGIC # Bank Holiday & Trading Calendar Scraper with LLM Extraction
# MAGIC
# MAGIC This notebook scrapes bank holidays and trading calendar information from various financial institutions and exchanges, then uses an LLM to extract structured holiday data.
# MAGIC
# MAGIC **Setup Instructions:**
# MAGIC 1. Update the API keys and endpoints in Cell 2
# MAGIC 2. Review and modify target URLs in Cell 3 if needed
# MAGIC 3. Run all cells sequentially

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Install Required Libraries

# COMMAND ----------

# MAGIC %pip install firecrawl-py beautifulsoup4 pandas requests python-dateutil --quiet
# MAGIC %pip install --upgrade databricks-sdk[openai]==0.60.0 --quiet
# MAGIC %pip install --upgrade typing_extensions pydantic_core pydantic firecrawl-py --quiet
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Configuration - UPDATE YOUR API KEYS HERE

# COMMAND ----------

# ============================================================================
# CONFIGURATION SECTION - UPDATE THESE VALUES
# ============================================================================

# Firecrawl API Configuration
FIRECRAWL_API_KEY = ""  # Replace with your Firecrawl API key

# LLM Model Configuration
LLM_ENDPOINT_NAME = "databricks-claude-3-7-sonnet"  # Model to use for extraction

# Scraping Configuration
SCRAPE_RETRIES = 3  # Number of retry attempts for failed scrapes
RETRY_DELAY = 5  # Seconds to wait between retries

# Unity Catalog Configuration
UC_CATALOG = ""  # Replace with your Unity Catalog name 
UC_SCHEMA = ""  # Replace with your schema name
UC_TABLE = "bank_holidays_raw"  # Replace with your table name

# ============================================================================

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Target Websites Configuration
# MAGIC
# MAGIC Define the URLs to scrape for each currency and exchange

# COMMAND ----------

# Target websites for scraping
websites = {
    "currencies": {
        "JPY": {
            "name": "Bank of Japan",
            "url": "https://www.boj.or.jp/en/about/outline/holi.htm"
        },
        "AUD": {
            "name": "Reserve Bank of Australia",
            "url": "https://www.rba.gov.au/schedules-events/bank-holidays-2025.html"
        },
        "SEK": {
            "name": "Sveriges Riksbank",
            "urls": [
                "https://www.riksbank.se/en-gb/press-and-published/calendar/holidays-2025/",
                "https://www.nationalbanken.dk/en/what-we-do/stable-prices-monetary-policy-and-the-danish-economy/bank-holidays"
            ]
        },
        "DKK": {
            "name": "Danmarks Nationalbank",
            "url": "https://www.nationalbanken.dk/en/what-we-do/stable-prices-monetary-policy-and-the-danish-economy/bank-holidays"
        },
        "NOK": {
            "name": "Norges Bank",
            "url": "https://www.norges-bank.no/en/topics/Norges-Banks-settlement-system/Settlement-days/"
        },
        "USD": {
            "name": "Federal Reserve Bank of New York",
            "url": "https://www.newyorkfed.org/aboutthefed/holiday_schedule.html"
        },
        "NZD": {
            "name": "New Zealand Government",
            "url": "https://www.employment.govt.nz/leave-and-holidays/public-holidays/public-holidays-and-anniversary-dates/"
        },
        "CZK": {
            "name": "Czech National Bank",
            "url": "https://www.cnb.cz/en/public/media-service/schedules-and-other-info/bank-holidays-in-the-czech-republic/"
        },
        "CAD": {
            "name": "Bank of Canada",
            "url": "https://www.bankofcanada.ca/press/upcoming-events/bank-of-canada-holiday-schedule/"
        }
    },
    "exchanges": {
        "WSE": {
            "name": "Warsaw Stock Exchange",
            "url": "https://www.gpw.pl/session-details"
        },
        "EURONEXT_IE": {
            "name": "Euronext Ireland",
            "url": "https://www.euronext.com/en/trading-information/trading-hours-holidays"
        },
        "NYSE": {
            "name": "New York Stock Exchange",
            "url": "https://www.nyse.com/markets/hours-calendars"
        },
        "ECB": {
            "name": "European Central Bank",
            "url": "https://www.ecb.europa.eu/ecb/contacts/working-hours/html/index.en.html"
        },
        "LSE": {
            "name": "London Stock Exchange",
            "url": "https://www.londonstockexchange.com/equities-trading/business-days"
        }
    }
}

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Initialize Libraries and Clients

# COMMAND ----------

import pandas as pd
import json
from datetime import datetime
from firecrawl import FirecrawlApp
from pyspark.sql import SparkSession
import time
from dateutil import parser
import re
from databricks.sdk import WorkspaceClient

# Initialize Spark session
spark = SparkSession.builder.appName("HolidayScraperLLM").getOrCreate()

# Initialize Firecrawl client
app = FirecrawlApp(api_key=FIRECRAWL_API_KEY)

# Initialize Databricks Workspace client
ws = WorkspaceClient()

# Get OpenAI-compatible client from Databricks SDK
client = ws.serving_endpoints.get_open_ai_client()

print("✓ All clients initialized successfully")
print(f"✓ Databricks SDK version: {ws.__class__.__module__}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Define LLM Extraction Configuration

# COMMAND ----------

# Response format schema for structured extraction
response_format = {
    "type": "json_schema",
    "json_schema": {
        "name": "extract_holidays",
        "description": "Extract holiday names, dates, and years from input text.",
        "schema": {
            "type": "object",
            "properties": {
                "holidays": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "date": {"type": "string"},
                            "name": {"type": "string"},
                            "year": {"type": "string"}
                        },
                        "required": ["date", "name", "year"]
                    }
                }
            }
        }
    }
}

# System prompt for LLM
SYSTEM_PROMPT = """
You are a diligent assistant extracting bank holidays.
From the input text, extract all relevant public or bank holiday names, their dates, and the year they apply to.
Return only objects with a date (even if ambiguous/unformatted), a holiday name, AND the year.
If there are section headers with years (like "2025" or "2026"), use those to determine which year each holiday belongs to.
Response: a list of objects [{"name": "...", "date": "...", "year": "..."}]
"""

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Define Helper Functions

# COMMAND ----------

def scrape_url(url, retries=SCRAPE_RETRIES):
    """
    Scrape a URL using Firecrawl with retry logic
    
    Args:
        url: URL to scrape
        retries: Number of retry attempts
    
    Returns:
        Scraped content or error dict
    """
    for attempt in range(retries):
        try:
            return app.scrape(url, formats=['markdown'])
        except Exception as e:
            if attempt < retries - 1:
                print(f"  ⚠ Attempt {attempt + 1} failed, retrying in {RETRY_DELAY}s...")
                time.sleep(RETRY_DELAY)
            else:
                print(f"  ✗ All attempts failed for {url}")
                return {"error": str(e), "url": url}

def extract_holidays_llm(text):
    """
    Extract holidays from text using Databricks LLM via OpenAI-compatible client
    
    Args:
        text: Markdown text to extract holidays from
    
    Returns:
        List of holiday dictionaries with 'name', 'date', and 'year' keys
    """
    try:
        # Call Databricks serving endpoint using OpenAI-compatible interface
        response = client.chat.completions.create(
            model=LLM_ENDPOINT_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": text}
            ],
            temperature=0.1,
            max_tokens=2000,
            response_format=response_format
        )
        
        # Extract the response content
        content = response.choices[0].message.content
        
        # Parse JSON response
        if isinstance(content, str):
            try:
                res = json.loads(content)
            except json.JSONDecodeError as e:
                print(f"  ⚠ Failed to parse JSON response: {e}")
                print(f"  Content: {content[:200]}...")
                res = {"holidays": []}
        else:
            res = content
            
        holidays = res.get("holidays", [])
        
        # Validate that each holiday has required fields
        valid_holidays = []
        for h in holidays:
            if isinstance(h, dict) and "name" in h and "date" in h and "year" in h:
                valid_holidays.append(h)
            else:
                print(f"  ⚠ Skipping invalid holiday entry: {h}")
        
        return valid_holidays
        
    except Exception as e:
        print(f"  ✗ LLM extraction error: {str(e)}")
        import traceback
        print(f"  Traceback: {traceback.format_exc()}")
        return []

def parse_date_string(date_str, month_str, year_str):
    """
    Parse a date string that may contain multiple dates (e.g., "1, 2, 3, 13")
    
    Args:
        date_str: String containing one or more day numbers
        month_str: Month name or number
        year_str: Year as string
    
    Returns:
        List of parsed date strings in YYYY-MM-DD format
    """
    import re
    from dateutil import parser
    
    parsed_dates = []
    
    # Extract all numbers from the date string
    day_numbers = re.findall(r'\d+', date_str)
    
    if not day_numbers:
        return []
    
    # Try to parse each day number
    for day in day_numbers:
        try:
            # Construct a date string
            date_to_parse = f"{year_str} {month_str} {day}"
            parsed_date = parser.parse(date_to_parse, fuzzy=True)
            parsed_dates.append(parsed_date.strftime('%Y-%m-%d'))
        except Exception as e:
            # If parsing fails, skip this date
            continue
    
    return parsed_dates

def expand_holiday_dates(holidays_list):
    """
    Expand holidays with multiple dates into separate rows
    
    Args:
        holidays_list: List of holiday dictionaries
    
    Returns:
        Expanded list with one row per date
    """
    import re
    from dateutil import parser as date_parser
    
    expanded_holidays = []
    
    for holiday in holidays_list:
        raw_date = holiday['raw_date']
        year = str(holiday.get('year', '')).strip()
        
        # Normalize different dash types to standard hyphen
        raw_date_normalized = raw_date.replace('–', '-').replace('—', '-').replace('−', '-')
        
        try:
            # Extract month name from the date string
            month_match = re.search(r'(January|February|March|April|May|June|July|August|September|October|November|December)', 
                                   raw_date_normalized, re.IGNORECASE)
            
            # Check for date range pattern (e.g., "29-31" or "29 - 31")
            range_match = re.search(r'(\d+)\s*-\s*(\d+)', raw_date_normalized)
            
            if range_match and month_match:
                # Date range found (e.g., "29-31 September")
                start_day = int(range_match.group(1))
                end_day = int(range_match.group(2))
                month_name = month_match.group(1)
                
                # Create a row for each day in the range
                for day in range(start_day, end_day + 1):
                    try:
                        # Check if year is already in the raw_date
                        if year in raw_date:
                            date_str = f"{month_name} {day}, {year}"
                        else:
                            date_str = f"{year} {month_name} {day}"
                        
                        parsed_date = date_parser.parse(date_str, fuzzy=True)
                        
                        expanded_holiday = holiday.copy()
                        expanded_holiday['parsed_date'] = parsed_date.strftime('%Y-%m-%d')
                        expanded_holidays.append(expanded_holiday)
                    except Exception as e:
                        # If parsing fails, keep original with null
                        expanded_holiday = holiday.copy()
                        expanded_holiday['parsed_date'] = None
                        expanded_holidays.append(expanded_holiday)
            
            # Check for comma-separated dates (e.g., "1, 2, 3, 13")
            elif ',' in raw_date_normalized and month_match:
                # Extract all day numbers
                days = re.findall(r'\b\d+\b', raw_date_normalized)
                month_name = month_match.group(1)
                
                # Create a separate row for each day
                for day in days:
                    try:
                        # Check if year is already in the raw_date
                        if year in raw_date:
                            date_str = f"{month_name} {day}, {year}"
                        else:
                            date_str = f"{year} {month_name} {day}"
                        
                        parsed_date = date_parser.parse(date_str, fuzzy=True)
                        
                        expanded_holiday = holiday.copy()
                        expanded_holiday['parsed_date'] = parsed_date.strftime('%Y-%m-%d')
                        expanded_holidays.append(expanded_holiday)
                    except Exception as e:
                        # If parsing fails, keep original with null
                        expanded_holiday = holiday.copy()
                        expanded_holiday['parsed_date'] = None
                        expanded_holidays.append(expanded_holiday)
            
            else:
                # Single date - no range or comma separation
                try:
                    # Normalize the date string
                    date_str = raw_date_normalized.strip()
                    
                    # Check if year is already in the date string
                    year_in_date = re.search(r'\b(19|20)\d{2}\b', date_str)
                    
                    if year_in_date:
                        # Year already present, parse directly
                        parsed_date = date_parser.parse(date_str, fuzzy=True)
                    elif year and year.strip():
                        # Add year if not present
                        date_str = f"{year} {date_str}"
                        parsed_date = date_parser.parse(date_str, fuzzy=True)
                    else:
                        # Try parsing without year
                        parsed_date = date_parser.parse(date_str, fuzzy=True)
                    
                    expanded_holiday = holiday.copy()
                    expanded_holiday['parsed_date'] = parsed_date.strftime('%Y-%m-%d')
                    expanded_holidays.append(expanded_holiday)
                except Exception as e:
                    # If parsing fails, keep original with null parsed_date
                    expanded_holiday = holiday.copy()
                    expanded_holiday['parsed_date'] = None
                    expanded_holidays.append(expanded_holiday)
        
        except Exception as e:
            # If any error, keep original
            expanded_holiday = holiday.copy()
            expanded_holiday['parsed_date'] = None
            expanded_holidays.append(expanded_holiday)
    
    return expanded_holidays

def process_site(symbol, info, site_type, results_list):
    """
    Process a single site (scrape and extract holidays)
    
    Args:
        symbol: Currency code or exchange symbol
        info: Dictionary with 'name' and 'url' or 'urls'
        site_type: 'currency' or 'exchange'
        results_list: List to append results to
    """
    # Handle both single URL and multiple URLs
    urls_to_scrape = info.get("urls") if "urls" in info else [info["url"]]
    
    for url in urls_to_scrape:
        print(f"\nProcessing {symbol} - {info['name']}")
        print(f"  Scraping: {url}")
        
        # Scrape the URL
        scraped = scrape_url(url)
        
        # Check if scraping was successful
        if "error" in scraped:
            print(f"  ✗ Scraping failed: {scraped['error']}")
            continue
            
        markdown_text = scraped.markdown.strip()
        
        if not markdown_text:
            print("  ⚠ No markdown text available")
            continue
        
        # Extract holidays using LLM
        holidays = extract_holidays_llm(markdown_text)
        
        if holidays:
            for h in holidays:
                results_list.append({
                    "symbol": symbol,
                    "name": info["name"],
                    "holiday_name": h["name"],
                    "raw_date": h["date"],
                    "year": h.get("year", ""),
                    "type": site_type,
                    "url": url,
                    "scraped_at": datetime.now().isoformat()
                })
            print(f"  ✓ Extracted {len(holidays)} holidays")
        else:
            print("  ⚠ No holidays extracted by LLM")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Execute Scraping and Extraction

# COMMAND ----------

# Initialize results list
results = []

print("=" * 80)
print("STARTING SCRAPING PROCESS")
print("=" * 80)

# Process currency websites
print("\n" + "=" * 80)
print("PROCESSING CURRENCIES")
print("=" * 80)
for symbol, info in websites["currencies"].items():
    process_site(symbol, info, "currency", results)

# Process exchange websites
print("\n" + "=" * 80)
print("PROCESSING EXCHANGES")
print("=" * 80)
for symbol, info in websites["exchanges"].items():
    process_site(symbol, info, "exchange", results)

print("\n" + "=" * 80)
print(f"SCRAPING COMPLETE - Total holidays extracted: {len(results)}")
print("=" * 80)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Transform and Expand Dates

# COMMAND ----------

# Convert to pandas DataFrame
holidays_df = pd.DataFrame(results)

print(f"Initial records extracted: {len(holidays_df)}")

# Expand dates (split multiple dates into separate rows)
expanded_results = expand_holiday_dates(results)

# Convert expanded results to DataFrame
holidays_df = pd.DataFrame(expanded_results)

# Display summary statistics
print(f"\nTotal records after date expansion: {len(holidays_df)}")
print(f"\nRecords by type:")
print(holidays_df.groupby('type').size())
print(f"\nRecords by symbol:")
print(holidays_df.groupby('symbol').size())
print(f"\nRecords with successfully parsed dates: {holidays_df['parsed_date'].notna().sum()}")
print(f"Records with unparseable dates: {holidays_df['parsed_date'].isna().sum()}")

# Display the results
display(holidays_df)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9. Save to Unity Catalog Delta Table

# COMMAND ----------

# Construct full table path
target_table = f"{UC_CATALOG}.{UC_SCHEMA}.{UC_TABLE}"

print(f"Saving to Unity Catalog table: {target_table}")

# Convert pandas DataFrame to Spark DataFrame
spark_df = spark.createDataFrame(holidays_df)

# Save to Unity Catalog Delta table
spark_df.write \
    .format("delta") \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .option("delta.enableChangeDataFeed", "true") \
    .saveAsTable(target_table)

print(f"✓ Successfully saved {spark_df.count()} records to table: {target_table}")

# Display table info
print(f"\nTable location: {spark.sql(f'DESCRIBE DETAIL {target_table}').select('location').collect()[0][0]}")
print(f"Table created/updated at: {datetime.now().isoformat()}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 10. Export Results (Optional)

# COMMAND ----------

# Uncomment to export as CSV to DBFS
# output_path = f"/dbfs/tmp/bank_holidays_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
# holidays_df.to_csv(output_path, index=False)
# print(f"✓ Results exported to: {output_path}")

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC **End of Notebook**
# MAGIC
# MAGIC Next steps:
# MAGIC - Review the extracted data for accuracy
# MAGIC - Optionally save to Delta table or export as CSV
# MAGIC - Set up scheduled runs using Databricks Jobs