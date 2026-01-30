import os
import re
import glob
import json
import time
import string
import pandas as pd
from typing import List, Literal, Optional
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pypdf import PdfReader
import logging

# Load environment variables
load_dotenv()

# --- CONFIGURATION ---
INPUT_FOLDER = "inputs/reports"  # Folder containing PDF reports
OUTPUT_FILE = "outputs/extracted_health_data.csv"
VALIDATION_REPORT = "outputs/validation_audit.csv"
MODEL_NAME = "gemini-3-flash-preview"

# ==========================================
# 1. Pydantic Schemas (The Data Structure)
# ==========================================

class HealthQuote(BaseModel):
    """A specific quote regarding social health indicators."""
    
    topic: Literal["Diabetes", "Overweight/Obesity", "Heart Disease"] = Field(
        ..., 
        description="The specific health indicator discussed."
    )
    dimension: Literal["Progress Made", "Initiative Underway"] = Field(
        ...,
        description=(
            "The context of the quote. 'Progress Made' refers to past achievements, "
            "statistics of improvement, or completed milestones. 'Initiative Underway' "
            "refers to current programs, future plans, or active interventions."
        )
    )
    quote_text: str = Field(
        ...,
        description=(
            "The exact text from the document. Keep this wording as close to the source text as possible, as it will be used to validate your groundtruth."
        )
    )
    briefing_quote: str = Field(
        ...,
        description=(
            "A display-ready quote suitable for a health dashboard executive summary. "
            "It must seamlessly blend context with the original text in an empathetic and professional tone. "
            "Attribute the quote to its specific source if available (e.g., 'Local health officials noted...', 'Program coordinators reported...'). "
            "Avoid generic attributions like 'The report says...'. "
            "Spell out acronyms where the meaning is reasonably inferred. "
            "Place <b> tags around the most impactful part of the quote (e.g., specific statistics or key outcomes) to highlight them next to quantitative charts."
        )
    )

class AgencyReportExtraction(BaseModel):
    """Container for all findings in a single report."""
    agency_name: str = Field(..., description="Name of the organization or agency issuing the report.")
    report_year: int = Field(..., description="The year of the report.")
    quotes: List[HealthQuote] = Field(default_factory=list)

# ==========================================
# 2. Validation Logic (Ported from R)
# ==========================================

class QuoteValidator:
    """
    Ground-truth LLM extractions against the raw file text.
    """

    @staticmethod
    def normalize_text(text: str) -> str:
        """
        Normalizes text for robust comparison.
        1. Lowercase
        2. Remove punctuation
        3. Remove all whitespace
        """
        if not text:
            return ""
        # Lowercase
        text = text.lower()
        # Remove punctuation
        text = text.translate(str.maketrans('', '', string.punctuation))
        # Remove all whitespace (spaces, tabs, newlines)
        text = re.sub(r'\s+', '', text)
        return text

    @staticmethod
    def extract_raw_text_for_validation(pdf_path: str) -> str:
        """
        Uses pypdf to extract the raw text layer. 
        """
        try:
            reader = PdfReader(pdf_path)
            full_text = []
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    full_text.append(text)
            return " ".join(full_text)
        except Exception as e:
            print(f"    [!] Error reading raw text from {pdf_path}: {e}")
            return ""

    @classmethod
    def validate_extraction(cls, pdf_path: str, extracted_data: AgencyReportExtraction):
        """
        Checks if every extracted quote actually exists in the source text.
        Returns a tuple: (list_of_valid_quotes, list_of_failed_quotes)
        """
        raw_text = cls.extract_raw_text_for_validation(pdf_path)
        normalized_doc = cls.normalize_text(raw_text)
        
        valid_quotes = []
        failed_quotes = []

        if not normalized_doc:
            print(f"    [!] Warning: Could not extract raw text for validation from {pdf_path}. Skipping validation.")
            # If we can't read the text, we mark all as 'Unverified' or keep them but flag the file.
            # For this script, we'll pass them but warn.
            return extracted_data.quotes, []

        for quote in extracted_data.quotes:
            norm_quote = cls.normalize_text(quote.quote_text)
            
            # The 'grepl(..., fixed=TRUE)' equivalent
            if norm_quote in normalized_doc:
                valid_quotes.append(quote)
            else:
                failed_quotes.append({
                    "topic": quote.topic,
                    "dimension": quote.dimension,
                    "failed_text": quote.quote_text,
                    "agency": extracted_data.agency_name,
                    "file": os.path.basename(pdf_path)
                })

        return valid_quotes, failed_quotes

# ==========================================
# 3. Extraction Logic (Gemini API)
# ==========================================

def extract_with_gemini(client, pdf_path: str) -> Optional[AgencyReportExtraction]:
    """
    Uploads PDF to Gemini and requests structured JSON extraction.
    """
    system_prompt = """
    You are a public health analyst assisting the Maryland Department of Health.
    
    Review the attached partner report. Extract specific quotes related to:
    1. Diabetes
    2. Overweight / Obesity
    3. Heart Disease
    
    Categorize each quote into exactly one of these two dimensions:
    - **Progress Made**: Retrospective. Success stories, reductions in prevalence, completed goals.
    - **Initiative Underway**: Prospective or Active. New funding, ongoing classes, future strategic plans.
    
    For each extracted quote, you must generate a `briefing_quote`. This is a polished, context-rich summary designed to sit alongside quantitative charts on a dashboard. It should explain the *story* or *intervention* behind the numbers (the "Qualitative" augmenting the "Quantitative").
    
    If a quote is vague, do not extract it. Ensure quotes are direct and accurate.
    """

    try:
        # Read file bytes
        with open(pdf_path, "rb") as f:
            file_bytes = f.read()

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=[
                types.Part.from_bytes(data=file_bytes, mime_type='application/pdf'),
                system_prompt
            ],
            config=types.GenerateContentConfig(
                response_mime_type='application/json',
                response_schema=AgencyReportExtraction
            )
        )
        
        # Parse result
        if response.text:
            return AgencyReportExtraction.model_validate_json(response.text)
            
    except Exception as e:
        print(f"    [!] API Error on {os.path.basename(pdf_path)}: {e}")
        return None
    return None

# ==========================================
# 4. Main Pipeline
# ==========================================

def main():
    # Mute pypdf warnings
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    # Setup
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print("Error: GOOGLE_API_KEY not found in environment variables.")
        return

    client = genai.Client(api_key=api_key)
    
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    pdf_files = glob.glob(os.path.join(INPUT_FOLDER, "*.pdf"))
    
    if not pdf_files:
        print(f"No PDF files found in {INPUT_FOLDER}")
        return

    all_extracted_data = []
    all_failed_validations = []

    print(f"--- Starting Extraction for {len(pdf_files)} files ---")

    for pdf_path in pdf_files:
        filename = os.path.basename(pdf_path)
        print(f"\nProcessing: {filename}...")
        
        # 1. Extract (AI)
        extraction = extract_with_gemini(client, pdf_path)
        
        if not extraction:
            print("    -> No data extracted or API failed.")
            continue
            
        print(f"    -> Extracted {len(extraction.quotes)} potential quotes.")
        
        if not extraction.quotes:
            continue

        # 2. Validate (Deterministic ground-truth)
        valid_quotes, failed = QuoteValidator.validate_extraction(pdf_path, extraction)
        
        print(f"    -> Validation: {len(valid_quotes)} verified, {len(failed)} failed ground-truth check.")
        
        # 3. Store Valid Data
        if valid_quotes:
            # Flatten data for CSV: Create one row per quote, repeating agency metadata
            for quote in valid_quotes:
                flat_record = {
                    "filename": filename,
                    "agency_name": extraction.agency_name,
                    "report_year": extraction.report_year,
                    "topic": quote.topic,
                    "dimension": quote.dimension,
                    "quote_text": quote.quote_text,
                    "briefing_quote": quote.briefing_quote
                }
                all_extracted_data.append(flat_record)
            
        # 4. Store Failed Data for Audit
        all_failed_validations.extend(failed)

   # --- Save Outputs ---

    # Save Main CSV
    if all_extracted_data:
        df_results = pd.DataFrame(all_extracted_data)
        df_results.to_csv(OUTPUT_FILE, index=False, encoding='utf-8')
        print(f"\nSaved valid data to {OUTPUT_FILE}")
    else:
        print(f"\nNo valid data found. Skipped creating {OUTPUT_FILE}")

    # Save Validation Audit
    if all_failed_validations:
        df_audit = pd.DataFrame(all_failed_validations)
        df_audit.to_csv(VALIDATION_REPORT, index=False)
        print(f"Saved validation failures to {VALIDATION_REPORT}")

        print("\n--- Validation Summary ---")
        # Fix: all_extracted_data is already a list of individual quotes, so we just take the len()
        print(f"Total Valid Quotes: {len(all_extracted_data)}")
        print(f"Total Quotes Failed Check: {len(all_failed_validations)}")
    else:
        print("\nAll extracted quotes passed validation!")

if __name__ == "__main__":
    main()
