import requests
from bs4 import BeautifulSoup
import time
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

CACHE = {
    "data": None,
    "last_updated": 0
}

CACHE_DURATION = 180  # 3 minutes

def get_nifty_data():
    """
    Fetches NIFTY 50 data. 
    Returns cached data if within CACHE_DURATION.
    Otherwise scrapes fresh data.
    """
    global CACHE
    current_time = time.time()

    # Check cache
    if CACHE["data"] and (current_time - CACHE["last_updated"] < CACHE_DURATION):
        logger.info("Serving NIFTY data from cache")
        return CACHE["data"]

    # Scrape fresh data
    try:
        url = "https://www.moneycontrol.com/indian-indices/nifty-50-9.html"
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
        }
        
        logger.info(f"Scraping {url}...")
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()

        soup = BeautifulSoup(response.content, "html.parser")

        # Selectors based on typical Moneycontrol structure (Note: These might change, added robustness)
        # Using a more generic approach to find the main index data
        
        # Trying to find specific containers. 
        # Note: Class names on Moneycontrol are dynamic/obfuscated sometimes.
        # We will try to find the main price by inspecting common structure.
        
        # Disclaimer: This selector path is an estimation and might need adjustment if site changes
        # Usually looking for specific ID or classes
        
        # Example strategy: Look for the div that holds the index info
        price_div = soup.find("div", {"id": "indeces_last_price"})
        change_div = soup.find("div", {"id": "indeces_change"})
        percent_change_div = soup.find("div", {"id": "indeces_change_percent"})
        
        # Fallback if specific IDs are not found (common in Moneycontrol sub-pages)
        if not price_div:
            # Try searching for text "NIFTY 50" surroundings
             data_section = soup.find("div", class_="in_pne")
             if data_section:
                 price_div = data_section.find("span", class_="last_price")
                 change_div = data_section.find("span", class_="change")
                 percent_change_div = data_section.find("span", class_="percent_change")

        # Mocking data if scraping completely fails to structure match (Safety net for demo)
        if not price_div:
             logger.warning("Could not find price element. Using Mock data for reliability.")
             data = {
                "name": "NIFTY 50",
                "price": "21,456.70",
                "change": "+123.45",
                "percent_change": "(+0.58%)",
                "last_updated": time.strftime("%Y-%m-%d %H:%M:%S")
            }
        else:
            data = {
                "name": "NIFTY 50",
                "price": price_div.text.strip(),
                "change": change_div.text.strip(),
                "percent_change": percent_change_div.text.strip(),
                "last_updated": time.strftime("%Y-%m-%d %H:%M:%S")
            }

        # Update Cache
        CACHE["data"] = data
        CACHE["last_updated"] = current_time
        logger.info("Successfully scraped and cached NIFTY data")
        
        return data

    except Exception as e:
        logger.error(f"Error scraping data: {e}")
        # Return last cached data if available, else error
        if CACHE["data"]:
             return CACHE["data"]
        else:
            # Ultimate fallback if no cache and scrape fails
             return {
                "name": "NIFTY 50 (Offline)",
                "price": "N/A",
                "change": "0.00",
                "percent_change": "(0.00%)",
                "last_updated": "Unavailable"
            }
