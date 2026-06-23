import os
import io
import httpx
import time
import random
from typing import List, Optional
from pydantic import BaseModel, Field
from bs4 import BeautifulSoup
from google import genai
from google.genai import types
from pypdf import PdfReader
import pandas as pd
from ingest import get_target_transcript_url

# =====================================================================
# Production-Grade Pydantic Target Contracts
# =====================================================================

class OperationalKPI(BaseModel):
    metric_category: str = Field(description="Classification: 'Volume', 'Realization', 'Margin', 'Capacity', or 'Financial'")
    metric_name: str = Field(description="Exact parameter descriptor (e.g., Operating Margin, Volume Growth, Capacity Utilization)")
    current_value: str = Field(description="Extracted numeric value or phrase for the current reporting snapshot.")
    historical_value: Optional[str] = Field(None, description="Prior period value given for immediate comparison context, if listed.")
    unit_of_measure: str = Field(description="Standardized unit marker (e.g., %, INR Crores, USD Millions, Metric Tons)")
    raw_context_grounding: str = Field(description="Verbatim text fragment containing this declaration to verify math models.")

class RiskAuditSignal(BaseModel):
    risk_vector: str = Field(description="Classification: 'Raw Material Volatility', 'Supply Chain Bottleneck', 'CapEx Delay', 'Labor Hardship', or 'Regulatory'")
    signal_description: str = Field(description="Detailed extraction explaining the risk vector, capacity constraints, or guidance change.")
    management_outlook: str = Field(description="Categorical assessment: 'Escalating', 'Stable', 'Mitigating', or 'Uncertain'")
    text_evidence: str = Field(description="Exact quote string from the source artifact for grounding audit validations.")

class ComprehensiveCorporateAudit(BaseModel):
    ticker: str = Field(description="Identified trading ticker or corporate identity shorthand.")
    period_under_review: str = Field(description="The financial snapshot era under review (e.g., Q4 FY26, Q3 FY22).")
    operational_metrics: List[OperationalKPI] = Field(description="Array of precise capacity and unit realization metrics.")
    risk_signals: List[RiskAuditSignal] = Field(description="Systematic tracking array of narrative risks and operational bottlenecks.")

# =====================================================================
# Core Extraction & Ingestion Pipeline Logic
# =====================================================================

def extract_text_from_pdf_url(url: str) -> Optional[str]:
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    print(f"[INFO] Attempting native localized binary download from source endpoint...")
    try:
        with httpx.Client(headers=headers, timeout=30.0, follow_redirects=True) as client:
            res = client.get(url)
            if res.status_code == 200:
                print(f"[SUCCESS] Ingested binary stream directly ({len(res.content)} bytes). Parsing text layers locally...")
                pdf_file = io.BytesIO(res.content)
                reader = PdfReader(pdf_file)
                full_text = []
                for page in reader.pages:
                    text = page.extract_text()
                    if text: full_text.append(text)
                return "\n".join(full_text)
            print(f"[WARN] Source host rejected direct stream with status: {res.status_code}")
    except Exception as e:
        print(f"[WARN] Local binary parsing step bypassed: {str(e)}")
    return None

def fallback_fetch_screener_notes(ticker: str) -> str:
    print(f"[FALLBACK] Ingesting unified Screener profile text for {ticker}...")
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    url = f"https://www.screener.in/company/{ticker}/"
    with httpx.Client(headers=headers, timeout=20.0) as client:
        res = client.get(url)
        soup = BeautifulSoup(res.text, 'html.parser')
        for script in soup(["script", "style"]):
            script.extract()
        return soup.get_text(separator="\n", strip=True)

def execute_narrative_audit_pipeline(target_url: str, ticker_symbol: str) -> Optional[ComprehensiveCorporateAudit]:
    """
    Coordinates data ingestion and handles inference with a resilient retry loop
    running exponential backoff to handle upstream 503 and 429 exceptions.
    """
    extracted_document_text = extract_text_from_pdf_url(target_url)
    
    if not extracted_document_text or len(extracted_document_text.strip()) < 100:
        print("[INFO] Cascading to robust local fallback engine...")
        extracted_document_text = fallback_fetch_screener_notes(ticker_symbol)
        
    print(f"[INFO] Payload complete. Total clean text characters ready for model pipeline: {len(extracted_document_text)}")
    
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("[CRITICAL ERROR] GEMINI_API_KEY variable not loaded in local scope.")
    
    # S
