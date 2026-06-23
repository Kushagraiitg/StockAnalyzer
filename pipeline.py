import os
import io
import httpx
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

import time
import random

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
    
    client = genai.Client(http_options={'headers': {'x-goog-api-key': api_key}})
    
    analyst_system_instruction = f"""
    You are a forensic institutional equity analyst tracking Indian equities. 
    Your objective is to extract subtle operational metrics and narrative contradictions from this corporate document text for ticker: {ticker_symbol}.
    
    CRITICAL ANALYSIS FOCUS:
    1. Isolate real volume indicators, margins, order books, and capacity utilization levels.
    2. Execute a narrative risk audit: Identify admissions regarding raw material price variations, capacity delays, or execution hurdles.
    
    EXTRACT ONLY REAL DATA. Do not infer values. If comparison metrics are missing, leave them null.
    """
    
    # Resiliency Loop Configurations
    max_retries = 5
    base_delay = 4.0  # Start with a 4-second initial pause
    
    for attempt in range(max_retries):
        print(f"[INFO] Injecting payload directly into gemini-2.5-flash execution context (Attempt {attempt + 1}/{max_retries})...")
        try:
            response = client.models.generate_content(
                model='gemini-2.5-flash',
                contents=[extracted_document_text, analyst_system_instruction],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=ComprehensiveCorporateAudit,
                    temperature=0.0,
                ),
            )
            # If inference passes cleanly, parse and return the structured model object
            return ComprehensiveCorporateAudit.model_validate_json(response.text)
            
        except Exception as e:
            error_msg = str(e)
            # Catch transient platform capacity hurdles (503 or 429)
            if "503" in error_msg or "429" in error_msg or "UNAVAILABLE" in error_msg:
                if attempt == max_retries - 1:
                    print(f"[CRITICAL] Max backoff retries exhausted. Inference failing out permanently: {error_msg}")
                    return None
                
                # Calculate exponential backoff with full jitter to break up concurrent request collisions
                delay = (base_delay * (2 ** attempt)) + random.uniform(0, 2.0)
                print(f"[WARN] Upstream server capacity limit hit ({error_msg}). Backing off for {delay:.2f} seconds...")
                time.sleep(delay)
            else:
                # Fail immediately if it encounters a structural coding defect or authentication exception
                print(f"[ERROR] Non-transient API processing error encountered: {error_msg}")
                return None
                
    return None
# =====================================================================
# Phase 4: Quantimental Filtering & Pandas Analytics Layer
# =====================================================================

def calculate_quantimental_sentiment_score(audit_data: ComprehensiveCorporateAudit) -> pd.DataFrame:
    """
    Ingests structural Pydantic objects, maps elements into vectorized Pandas structures,
    and applies analytical scoring constraints to determine operational risk momentum.
    """
    print("\n[INFO] Initializing Phase 4 Local Quantimental Engine processing loop...")
    
    # 1. Transform Pydantic Lists to Pandas DataFrames natively
    metrics_data = [m.model_dump() for m in audit_data.operational_metrics]
    risks_data = [r.model_dump() for r in audit_data.risk_signals]
    
    df_metrics = pd.DataFrame(metrics_data)
    df_risks = pd.DataFrame(risks_data)
    
    # Initialize base mathematical alpha score
    base_alpha_score = 100.0
    deductions = 0.0
    additions = 0.0
    
    print(f"[QUANT MODULE] Vectorized Risk Data Shape: {df_risks.shape}")
    
    if not df_risks.empty:
        # Categorical penalty loops based on management tone shifting matrices
        # Escalating risk strips 25 points, Stable/Uncertain risks strip 10 points
        df_risks['penalty'] = df_risks['management_outlook'].apply(
            lambda x: 25.0 if x.lower() == 'escalating' else (10.0 if x.lower() in ['stable', 'uncertain'] else 0.0)
        )
        deductions = df_risks['penalty'].sum()
        
    if not df_metrics.empty:
        # Look for explicit margin keywords to reward margin-accretive growth parameters
        margin_matches = df_metrics[df_metrics['metric_name'].str.contains('Margin|EBITDA|Profit', case=False, na=False)]
        additions = len(margin_matches) * 5.0  # Reward 5 points per expanding core operating metric
        
    final_score = base_alpha_score - deductions + additions
    print(f"[QUANT SENTIMENT ANALYSIS] Base: 100 | Deductions: -{deductions} | Additions: +{additions} | FINAL SIGNAL SCORE: {final_score}")
    
    # Compile a quick tracking summary row object
    summary_matrix = {
        "Ticker": [audit_data.ticker],
        "Period": [audit_data.period_under_review],
        "KPI_Count": [len(df_metrics)],
        "Risk_Count": [len(df_risks)],
        "Alpha_Score": [final_score]
    }
    return pd.DataFrame(summary_matrix)

if __name__ == "__main__":
    TARGET_ASSET = "TCS"
    
    # 1. Execute Ingestion Phase
    target_document_url = get_target_transcript_url(TARGET_ASSET)
    
    if target_document_url:
        print(f"[SUCCESS] Ingestion engine resolved target resource location link: {target_document_url}")
        
        # 2. Execute Structured Analysis Audit Phase
        final_audit = execute_narrative_audit_pipeline(target_document_url, TARGET_ASSET)
        
        if final_audit:
            print("\n" + "="*60)
            print("[INTEGRATION PASSED]: PHASE 3 INFRASTRUCTURE VALIDATED")
            print("="*60)
            
            # 3. Fire Phase 4 Quant Matrix Filtering Logic using pandas
            df_signal = calculate_quantimental_sentiment_score(final_audit)
            
            print("\n" + "="*60)
            print("[PHASE 4 COMPLETE] QUANTIMENTAL MATRIX CONTEXT")
            print("="*60)
            print(df_signal.to_string(index=False))
        else:
            print("\n[INTEGRATION TEST FAILED]: Inference processing returned errors.")
    else:
        print("\n[INTEGRATION TEST FAILED]: Ingestion engine could not resolve target URL mapping.")
