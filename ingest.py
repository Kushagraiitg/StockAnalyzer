import os
import httpx
from typing import Optional
from bs4 import BeautifulSoup

HTTPX_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
}

def get_target_transcript_url(ticker: str) -> Optional[str]:
    """Scrapes Screener to locate the absolute public corporate download link."""
    print(f"[INFO] Initializing search registries for Ticker: {ticker}")
    with httpx.Client(headers=HTTPX_HEADERS, timeout=30.0, follow_redirects=True) as client:
        try:
            search_url = f"https://www.screener.in/api/company/search/?q={ticker}"
            search_res = client.get(search_url)
            if search_res.status_code != 200 or not search_res.json():
                print(f"[ERROR] Failed to resolve company mappings for token: {ticker}")
                return None
                
            raw_path = search_res.json()[0]['url']
            canonical_tokens = [t for t in raw_path.split('/') if t and t != 'consolidated' and t != 'standalone']
            clean_slug = "/" + "/".join(canonical_tokens) + "/"
            
            profile_url = f"https://www.screener.in{clean_slug}"
            profile_res = client.get(profile_url)
            if profile_res.status_code != 200:
                print(f"[ERROR] Base profile page collection failed with status: {profile_res.status_code}")
                return None
                
            soup = BeautifulSoup(profile_res.text, 'html.parser')
            links = []
            for a in soup.find_all('a', href=True):
                href = a['href']
                if "concall" in href.lower() or "transcript" in href.lower():
                    links.append(href)
            
            if not links:
                print(f"[WARN] No programmatic transcript components located for {ticker}.")
                return None
                
            target_url = links[0]
            if not target_url.startswith("http"):
                if target_url.startswith("//"):
                    target_url = "https:" + target_url
                else:
                    target_url = "https://www.screener.in" + target_url
            return target_url
        except Exception as e:
            print(f"[ERROR] Exception during Screener crawling layer: {str(e)}")
            return None

if __name__ == "__main__":
    TEST_TICKER = "TCS"
    download_link = get_target_transcript_url(TEST_TICKER)
    if download_link:
        print(f"\n[INTEGRATION TEST PASSED]: Target URL extracted successfully: {download_link}")
    else:
        print("\n[INTEGRATION TEST FAILED]: URL extraction failed.")
