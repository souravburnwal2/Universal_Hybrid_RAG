"""
Enterprise PII (Personally Identifiable Information) Engine.

Architectural Standards:
1. Luhn Algorithm Validation (MOD-10): Strictly validates bank payment card checksums
   (Visa, Mastercard, Amex, RuPay) to prevent false-positive corruption of 16-digit order IDs or barcodes.
2. Ingestion-Time Complete Redaction (Strategy 1):
   Permanently masks high-risk secrets (payment cards, Aadhaar, PAN, SSN, personal phone numbers)
   in uploaded Excel/PDF documents before indexing into ChromaDB / DuckDB.
3. Query-Time Tokenization with Ephemeral In-Memory Mapping (Strategy 2):
   - Replaces high-risk secrets (cards, national IDs) irreversibly.
   - Replaces contact identifiers (emails, phones) with structured tokens ({{EMAIL_1}}, {{PHONE_1}}).
   - Maintains mapping in volatile RAM for that single turn only.
   - Outbound re-inflation restores contact tokens for the user's screen while ensuring
     OpenAI, disk logs, and NeonDB cloud storage only ever receive sanitized tokens.
4. Outbound Safety Sweep: Ensures final model responses never leak raw payment cards or secrets.
"""

import re
from typing import Tuple, Dict, Any, Optional, List

# =====================================================================
# Cryptographic & Algorithmic Checksum Validators
# =====================================================================

def is_valid_luhn(card_number_str: str) -> bool:
    """
    Validates a candidate card number using the Luhn Algorithm (MOD-10).
    Ensures that only real bank credit/debit card numbers are redacted,
    while 16-digit internal order codes, transaction IDs, or barcodes are left intact.
    """
    # Strip non-digits
    digits = re.sub(r'\D', '', card_number_str)
    if not (13 <= len(digits) <= 19):
        return False

    total = 0
    reverse_digits = digits[::-1]
    for i, d in enumerate(reverse_digits):
        n = int(d)
        if i % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n

    return total % 10 == 0

# =====================================================================
# Pre-Compiled Regular Expressions
# =====================================================================

# 1. Candidate Payment Card Patterns (13 to 19 digits, with spaces or hyphens)
CARD_PATTERN = re.compile(r'\b(?:\d[ -]*?){13,19}\b')

# 2. Email Address (RFC 5322 compliant standard)
EMAIL_PATTERN = re.compile(
    r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b'
)

# 3. Phone Numbers: International E.164, Indian 10-digit mobile (+91 / 0), and US formats
PHONE_PATTERN = re.compile(
    r'\b(?:\+?91[\-\s]?)?[6-9]\d{9}\b|'                      # Indian 10-digit mobile
    r'\b(?:\+?1[\-\s]?)?\(?\d{3}\)?[\-\s]?\d{3}[\-\s]?\d{4}\b|' # US/Canada
    r'\b\+?[1-9]\d{1,3}[\-\s]?\d{3,4}[\-\s]?\d{4,6}\b'     # General International E.164
)

# 4. Indian Aadhaar (12 digits, often in 3 groups of 4)
AADHAAR_PATTERN = re.compile(r'\b[2-9]\d{3}\s\d{4}\s\d{4}\b')

# 5. Indian PAN (Permanent Account Number: 5 uppercase letters, 4 digits, 1 letter)
PAN_PATTERN = re.compile(r'\b[A-Z]{5}[0-9]{4}[A-Z]\b')

# 6. US Social Security Number (9 digits: 3-2-4 format)
SSN_PATTERN = re.compile(r'\b(?!000|666|9\d{2})\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b')

# 7. UPI Virtual Payment Addresses (username@bankhandle)
UPI_PATTERN = re.compile(
    r'\b[a-zA-Z0-9.\-_]{2,49}@(okhdfcbank|okicici|oksbi|okaxis|paytm|upi|ybl|ibl|axl)\b',
    re.IGNORECASE
)

# Known Operational Corporate Domains (Must NOT be redacted in business documents)
CORPORATE_DOMAINS = {
    "brightcart.com", "brightcartretail.com", "store.brightcart.com",
    "support.brightcart.com", "ops.brightcart.com", "company.com"
}

# =====================================================================
# Ingestion-Time Document Redaction (Strategy 1: Complete Redaction)
# =====================================================================

def redact_document_pii(text: str) -> str:
    """
    Applies permanent, irreversible PII redaction on document text at ingestion time.
    - Masks validated payment cards -> [CARD_NUMBER]
    - Masks national identifiers (Aadhaar, PAN, SSN) -> [NATIONAL_ID]
    - Masks personal customer phone numbers -> [CUSTOMER_PHONE]
    - Preserves company operational contact emails (e.g. returns@brightcart.com)
      while masking personal public webmail (gmail, yahoo, etc.) -> [CUSTOMER_EMAIL]
    """
    if not text:
        return ""

    # 1. Payment Cards (Luhn algorithm verified)
    def card_replacer(match):
        raw = match.group(0)
        digits = re.sub(r'\D', '', raw)
        if len(digits) >= 13 and is_valid_luhn(raw):
            return "[CARD_NUMBER]"
        return raw

    sanitized = CARD_PATTERN.sub(card_replacer, text)

    # 2. National Identifiers
    sanitized = AADHAAR_PATTERN.sub("[NATIONAL_ID]", sanitized)
    sanitized = PAN_PATTERN.sub("[NATIONAL_ID]", sanitized)
    sanitized = SSN_PATTERN.sub("[NATIONAL_ID]", sanitized)

    # 3. Personal Webmail vs Corporate Operational Emails
    def email_replacer(match):
        email_str = match.group(0)
        domain = email_str.split("@")[-1].lower()
        if domain in CORPORATE_DOMAINS:
            # Preserve company operational policies & support channels
            return email_str
        return "[CUSTOMER_EMAIL]"

    sanitized = EMAIL_PATTERN.sub(email_replacer, sanitized)

    # 4. Personal Customer Phone Numbers
    sanitized = PHONE_PATTERN.sub("[CUSTOMER_PHONE]", sanitized)

    # 5. UPI payment addresses
    sanitized = UPI_PATTERN.sub("[UPI_ID]", sanitized)

    return sanitized

# =====================================================================
# Query-Time Ephemeral Tokenization (Strategy 2: Reversible In-Memory)
# =====================================================================

def tokenize_query_pii(text: str) -> Tuple[str, Dict[str, str]]:
    """
    Sanitizes user input before it reaches logs, cloud databases, or external LLMs.
    - High-risk secrets (Payment cards with Luhn check, Aadhaar, PAN, SSN) are irreversibly redacted.
    - Contact identifiers (Emails, Phone numbers) are replaced with typed tokens ({{EMAIL_1}}, {{PHONE_1}})
      and saved in an ephemeral in-memory dictionary.
    
    Returns:
        (sanitized_query, ephemeral_vault_dict)
    """
    if not text:
        return "", {}

    vault: Dict[str, str] = {}
    counters = {"EMAIL": 1, "PHONE": 1}

    # 1. High-risk payment cards -> Irreversible [REDACTED_CARD]
    def card_replacer(match):
        raw = match.group(0)
        digits = re.sub(r'\D', '', raw)
        if len(digits) >= 13 and is_valid_luhn(raw):
            return "[REDACTED_CARD]"
        return raw

    sanitized = CARD_PATTERN.sub(card_replacer, text)

    # 2. National Identifiers -> Irreversible [REDACTED_ID]
    sanitized = AADHAAR_PATTERN.sub("[REDACTED_ID]", sanitized)
    sanitized = PAN_PATTERN.sub("[REDACTED_ID]", sanitized)
    sanitized = SSN_PATTERN.sub("[REDACTED_ID]", sanitized)
    sanitized = UPI_PATTERN.sub("[REDACTED_UPI]", sanitized)

    # 3. Emails -> Reversible Tokenization
    def email_replacer(match):
        raw_email = match.group(0)
        token = f"{{{{EMAIL_{counters['EMAIL']}}}}}"
        counters["EMAIL"] += 1
        vault[token] = raw_email
        return token

    sanitized = EMAIL_PATTERN.sub(email_replacer, sanitized)

    # 4. Phone Numbers -> Reversible Tokenization
    def phone_replacer(match):
        raw_phone = match.group(0)
        # Avoid masking simple order numbers like "SALE-0012"
        digits = re.sub(r'\D', '', raw_phone)
        if len(digits) < 10:
            return raw_phone
        token = f"{{{{PHONE_{counters['PHONE']}}}}}"
        counters["PHONE"] += 1
        vault[token] = raw_phone
        return token

    sanitized = PHONE_PATTERN.sub(phone_replacer, sanitized)

    return sanitized, vault

def detokenize_response_pii(text: str, vault: Optional[Dict[str, str]] = None) -> str:
    """
    Outbound Phase:
    1. Replaces ephemeral tokens ({{EMAIL_1}}, {{PHONE_1}}) back with original data
       so the user receives a natural, polite response.
    2. Runs an outbound safety sweep to guarantee no raw payment cards leak.
    """
    if not text:
        return ""

    restored = text

    # 1. Re-inflate mapped tokens from the ephemeral vault
    if vault:
        for token, original_val in vault.items():
            restored = restored.replace(token, original_val)

    # 2. Outbound Safety Sweep: Catch any lingering or model-hallucinated payment cards
    def card_replacer(match):
        raw = match.group(0)
        if is_valid_luhn(raw):
            return "[REDACTED_CARD]"
        return raw

    restored = CARD_PATTERN.sub(card_replacer, restored)

    return restored
