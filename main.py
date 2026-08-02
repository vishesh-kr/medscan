"""
scan_medicine_strip_gemini.py

Scan a photo of a medicine strip/blister pack using Google's Gemini Flash
model (free tier) and extract:
  - Medicine name
  - Manufacturing (MFG) date
  - Expiry (EXP) date
  - Batch number

Why Gemini instead of Tesseract:
  Gemini Flash is a multimodal model — it "reads" the image directly and
  understands context (e.g. it knows "EXP 08/27" means expiry even if the
  label is stylized, embossed, or in a slightly different format), which is
  far more robust than regex-over-raw-OCR-text for messy strip photos.

Setup:
  1. Get a free API key from Google AI Studio: https://aistudio.google.com/apikey
     (no credit card required for the free tier)
  2. pip install google-genai pillow --break-system-packages
  3. Set your key as an environment variable:
       export GEMINI_API_KEY="your-api-key-here"      (macOS/Linux)
       $env:GEMINI_API_KEY="your-api-key-here"         (Windows PowerShell)

Usage:
    python scan_medicine_strip_gemini.py path/to/strip.jpg
    python scan_medicine_strip_gemini.py path/to/strip.jpg --model gemini-3-flash

    # Multiple images of the same strip (e.g. front + back) — Gemini will
    # look at all of them together and combine whatever's visible in each:
    python scan_medicine_strip_gemini.py front.jpg back.jpg

Note on model names:
  Google renames/retires Gemini models fairly often, and free-tier
  eligibility shifts between them. This script defaults to "gemini-2.5-flash"
  (a free-tier model as of mid-2026). If that model 404s or is unavailable
  in your project, list what you actually have access to:
      from google import genai
      client = genai.Client()
      for m in client.models.list():
          print(m.name)
  and pass a working one via --model.
"""

import argparse
import json
import os
import sys
from pathlib import Path

from google import genai
from google.genai import types


PROMPT = """You are looking at one or more photos of the SAME medicine strip,
blister pack, or box (e.g. front and back). Read all visible printed/embossed
text carefully across all images, including small or low-contrast text, and
extract the following fields. Combine information across images — e.g. the
name might only be visible in one photo and the batch number only in another.

- name: the medicine's brand/product name (as printed, including strength e.g. "500mg" if shown)
- mfg_date: manufacturing date (as printed, e.g. "MFG" / "MFD" / "Pkd"), or null if not visible
- expiry_date: expiry date (as printed, e.g. "EXP" / "Use before"), or null if not visible
- batch_no: batch or lot number (e.g. "B.No" / "Batch No" / "Lot No"), or null if not visible

Rules:
- Only report what is actually visible in the image. Do not guess or hallucinate values.
- If a field is unreadable or not present, set it to null.
- Keep dates in the same format they're printed in (don't reformat them).
- Respond with ONLY a JSON object, no other text, in this exact shape:
{"name": string|null, "mfg_date": string|null, "expiry_date": string|null, "batch_no": string|null}
"""


def _mime_type_for(path: str) -> str:
    return {
        ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
        ".png": "image/png", ".webp": "image/webp",
    }.get(Path(path).suffix.lower(), "image/jpeg")


def scan_strip(image_paths: list, model: str) -> dict:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY environment variable not set. "
            "Get a free key at https://aistudio.google.com/apikey"
        )

    client = genai.Client(api_key=api_key)

    image_parts = [
        types.Part.from_bytes(data=Path(p).read_bytes(), mime_type=_mime_type_for(p))
        for p in image_paths
    ]

    response = client.models.generate_content(
        model=model,
        contents=[*image_parts, PROMPT],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0,  # deterministic, factual extraction — not creative
        ),
    )

    return json.loads(response.text)


def main():
    parser = argparse.ArgumentParser(description="Extract medicine strip details using Gemini Flash.")
    parser.add_argument("images", nargs="+", help="Path(s) to the medicine strip image(s) — pass one, or several (e.g. front and back) separated by spaces")
    parser.add_argument(
        "--model", default="gemini-2.5-flash",
        help="Gemini model to use (default: gemini-2.5-flash). "
             "Try gemini-3-flash or gemini-3.5-flash if you have access and want a newer model."
    )
    args = parser.parse_args()

    try:
        result = scan_strip(args.images, args.model)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    print("\n--- Extracted Details ---")
    print(f"Name        : {result.get('name') or 'Not found'}")
    print(f"MFG Date    : {result.get('mfg_date') or 'Not found'}")
    print(f"Expiry Date : {result.get('expiry_date') or 'Not found'}")
    print(f"Batch No.   : {result.get('batch_no') or 'Not found'}")


if __name__ == "__main__":
    main()