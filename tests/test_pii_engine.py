import os
import sys
import json
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.agent.pii_engine import (
    is_valid_luhn,
    redact_document_pii,
    tokenize_query_pii,
    detokenize_response_pii
)
from src.agent.graph import get_agent
from langchain_core.messages import HumanMessage

class TestPIIEngine(unittest.TestCase):

    # =================================================================
    # Luhn Algorithm Tests (MOD-10 Checksum)
    # =================================================================

    def test_01_luhn_algorithm_validation(self):
        """Luhn validates authentic payment card checksums and rejects random 16-digit strings."""
        # Standard test card numbers (valid Luhn)
        valid_visa = "4532015112830366"
        valid_mc = "5105105105105100"
        self.assertTrue(is_valid_luhn(valid_visa))
        self.assertTrue(is_valid_luhn(valid_mc))

        # Invalid checksums (e.g. order IDs or altered digits)
        invalid_id = "1234567890123456"
        invalid_card = "4532015112830367"
        self.assertFalse(is_valid_luhn(invalid_id))
        self.assertFalse(is_valid_luhn(invalid_card))

    # =================================================================
    # Ingestion-Time Document Redaction (Strategy 1: Complete Redaction)
    # =================================================================

    def test_02_ingestion_redact_payment_cards_with_luhn(self):
        """Ingestion redacts real payment cards but preserves 16-digit order numbers."""
        text = "Customer card was 4532-0151-1283-0366 for order 1234567890123456."
        redacted = redact_document_pii(text)
        self.assertIn("[CARD_NUMBER]", redacted)
        self.assertNotIn("4532-0151-1283-0366", redacted)
        # Order number with invalid Luhn must NOT be corrupted
        self.assertIn("1234567890123456", redacted)

    def test_03_ingestion_redact_national_identifiers(self):
        """Ingestion permanently redacts Indian Aadhaar, PAN, and US SSN."""
        text = "Employee Aadhaar: 2345 6789 0123, PAN: ABCDE1234F, SSN: 123-45-6789."
        redacted = redact_document_pii(text)
        self.assertNotIn("2345 6789 0123", redacted)
        self.assertNotIn("ABCDE1234F", redacted)
        self.assertNotIn("123-45-6789", redacted)
        self.assertEqual(redacted.count("[NATIONAL_ID]"), 3)

    def test_04_ingestion_corporate_vs_personal_email(self):
        """Ingestion preserves company operational support channels while masking personal webmail."""
        text = "Email returns@brightcart.com or personal customer rahul.verma@gmail.com."
        redacted = redact_document_pii(text)
        self.assertIn("returns@brightcart.com", redacted)
        self.assertNotIn("rahul.verma@gmail.com", redacted)
        self.assertIn("[CUSTOMER_EMAIL]", redacted)

    def test_05_ingestion_personal_phone_numbers(self):
        """Ingestion redacts customer mobile numbers."""
        text = "Customer called from +91 98765 43210 regarding damaged packaging."
        redacted = redact_document_pii(text)
        self.assertNotIn("98765 43210", redacted)
        self.assertIn("[CUSTOMER_PHONE]", redacted)

    # =================================================================
    # Query-Time Ephemeral Tokenization (Strategy 2: Reversible In-Memory)
    # =================================================================

    def test_06_query_tokenization_contact_identifiers(self):
        """Query-time replaces emails and phone numbers with typed tokens and creates RAM vault."""
        query = "Can you send the invoice to john.doe@example.com or call +91 9123456789?"
        sanitized, vault = tokenize_query_pii(query)

        self.assertIn("{{EMAIL_1}}", sanitized)
        self.assertIn("{{PHONE_1}}", sanitized)
        self.assertNotIn("john.doe@example.com", sanitized)
        self.assertNotIn("9123456789", sanitized)

        self.assertEqual(vault["{{EMAIL_1}}"], "john.doe@example.com")
        self.assertIn("9123456789", vault["{{PHONE_1}}"])

    def test_07_query_tokenization_irreversible_cards(self):
        """High-risk payment cards are irreversibly redacted at query time and never stored in vault."""
        query = "My card 4532-0151-1283-0366 was charged twice."
        sanitized, vault = tokenize_query_pii(query)

        self.assertIn("[REDACTED_CARD]", sanitized)
        self.assertNotIn("4532-0151-1283-0366", sanitized)
        # Vault must be empty (cards are never stored in vault)
        self.assertEqual(len(vault), 0)

    def test_08_outbound_detokenization_and_safety_sweep(self):
        """Outbound restores ephemeral contact tokens for the user and sweeps any card leaks."""
        vault = {"{{EMAIL_1}}": "customer@gmail.com"}
        response_text = "Receipt sent to {{EMAIL_1}} for transaction on card 4532015112830366."

        restored = detokenize_response_pii(response_text, vault=vault)
        # Email restored
        self.assertIn("customer@gmail.com", restored)
        self.assertNotIn("{{EMAIL_1}}", restored)
        # Card caught by safety sweep
        self.assertIn("[REDACTED_CARD]", restored)
        self.assertNotIn("4532015112830366", restored)

    # =================================================================
    # End-to-End Agent Graph PII Protection Tests
    # =================================================================

    def test_09_graph_end_to_end_pii_flow(self):
        """Agent graph sanitizes query before planner, logs only tokens, and detokenizes response."""
        agent = get_agent()
        query = "What is our policy on returning defective items? My contact is test.customer@gmail.com"
        resp = agent.invoke({"messages": [{"role": "user", "content": query}]})

        # Verify that internal messages were sanitized (PII masked before planner/storage)
        user_msgs = [m for m in resp["messages"] if isinstance(m, HumanMessage)]
        if user_msgs:
            self.assertIn("{{EMAIL_1}}", user_msgs[-1].content)
            self.assertNotIn("test.customer@gmail.com", user_msgs[-1].content)

        last_content = resp["messages"][-1].content
        parsed = json.loads(last_content)

        # No raw token leaks in final response
        self.assertNotIn("{{EMAIL_1}}", parsed["summary"])
        self.assertNotIn("{{PHONE_1}}", parsed["summary"])
        # Policy accurately returned
        self.assertIn("14 days", parsed["summary"])

if __name__ == "__main__":
    unittest.main()
