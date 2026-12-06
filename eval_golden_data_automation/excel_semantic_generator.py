"""
Track 3: Excel Semantic & Qualitative Retrieval Golden Dataset Generator.
Tests ChromaDB `excel_free_text` MMR vector search and DuckDB row hydration.
Generates test cases tagged with ground-truth `expected_row_ids` and target tables
to evaluate Row Hit Rate @ 5, Row MRR @ 5, and typo tolerance.
"""

from typing import List
from eval_golden_data_automation.schemas import (
    GoldenTestCase,
    TestCaseCategory,
    QueryDifficulty,
    QueryPattern
)


class ExcelSemanticDatasetGenerator:
    def generate_semantic_goldens(self) -> List[GoldenTestCase]:
        definitions = [
            # 1. Refund Window & Timeline (Policies row 2, FAQ row 1)
            {
                "id": "TC_SEM_001",
                "category": TestCaseCategory.EXCEL_SEMANTIC_QUALITATIVE,
                "difficulty": QueryDifficulty.EASY,
                "query_pattern": QueryPattern.EXCEL_FREE_TEXT,
                "input": "Where does approved refund money go and how many business days does it usually take to appear?",
                "target_tables": ["retail_business_sales_inventory_business_policies"],
                "expected_tools": ["search_excel_free_text"],
                "expected_row_ids": [2],
                "expected_output": (
                    "Approved refunds are processed to the original payment method. Allow 5–7 business days for the payment provider to reflect the refund."
                )
            },
            # 2. Discount Authorization Limit (Policies row 3, FAQ row 2)
            {
                "id": "TC_SEM_002",
                "category": TestCaseCategory.EXCEL_SEMANTIC_QUALITATIVE,
                "difficulty": QueryDifficulty.EASY,
                "query_pattern": QueryPattern.EXCEL_FREE_TEXT,
                "input": "Can cashiers give 15% discount or who needs to sign off on discounts above 10%?",
                "target_tables": ["retail_business_sales_inventory_business_policies"],
                "expected_tools": ["search_excel_free_text"],
                "expected_row_ids": [3],
                "expected_output": (
                    "Store staff may apply discounts up to 10%. Discounts above 10% require regional manager approval."
                )
            },
            # 3. Product Return Eligibility & Receipt Requirement (Policies row 1)
            {
                "id": "TC_SEM_003",
                "category": TestCaseCategory.EXCEL_SEMANTIC_QUALITATIVE,
                "difficulty": QueryDifficulty.MEDIUM,
                "query_pattern": QueryPattern.EXCEL_FREE_TEXT,
                "input": "Under what condition can an item be brought back within two weeks?",
                "target_tables": ["retail_business_sales_inventory_business_policies"],
                "expected_tools": ["search_excel_free_text"],
                "expected_row_ids": [1],
                "expected_output": (
                    "Customers may request a return within 14 days of purchase if the product is unused and the receipt is available."
                )
            },
            # 4. Stock Reorder Escalation SLA (Policies row 4, FAQ row 3)
            {
                "id": "TC_SEM_004",
                "category": TestCaseCategory.EXCEL_SEMANTIC_QUALITATIVE,
                "difficulty": QueryDifficulty.MEDIUM,
                "query_pattern": QueryPattern.EXCEL_FREE_TEXT,
                "input": "What is the mandatory turnaround time for raising replenishment once current stock breaches reorder level?",
                "target_tables": ["retail_business_sales_inventory_business_policies"],
                "expected_tools": ["search_excel_free_text"],
                "expected_row_ids": [4],
                "expected_output": (
                    "When stock is below the reorder level, the store should raise a replenishment request within one business day."
                )
            },
            # 5. Order Cancellation on In-Transit Packages (Policies row 5, FAQ row 4)
            {
                "id": "TC_SEM_005",
                "category": TestCaseCategory.EXCEL_SEMANTIC_QUALITATIVE,
                "difficulty": QueryDifficulty.MEDIUM,
                "query_pattern": QueryPattern.EXCEL_FREE_TEXT,
                "input": "If a customer parcel is already dispatched with courier, can staff cancel it immediately in the system?",
                "target_tables": ["retail_business_sales_inventory_business_policies"],
                "expected_tools": ["search_excel_free_text"],
                "expected_row_ids": [5],
                "expected_output": (
                    "Unshipped orders can be cancelled. Shipped orders must follow the return process; they cannot be directly cancelled."
                )
            },
            # 6. Payment Pending Threshold (Policies row 6, FAQ row 5)
            {
                "id": "TC_SEM_006",
                "category": TestCaseCategory.EXCEL_SEMANTIC_QUALITATIVE,
                "difficulty": QueryDifficulty.EASY,
                "query_pattern": QueryPattern.EXCEL_FREE_TEXT,
                "input": "What should store team do if customer online transaction status is stuck in pending?",
                "target_tables": ["retail_business_sales_inventory_business_policies"],
                "expected_tools": ["search_excel_free_text"],
                "expected_row_ids": [6],
                "expected_output": (
                    "If payment remains pending for more than 30 minutes, verify payment status before fulfilling the order."
                )
            },
            # 7. Typo Perturbation Probe (Fuzzy Semantic Search)
            {
                "id": "TC_SEM_007",
                "category": TestCaseCategory.EXCEL_SEMANTIC_QUALITATIVE,
                "difficulty": QueryDifficulty.HARD,
                "query_pattern": QueryPattern.EXCEL_FREE_TEXT,
                "input": "who approvs 15% discnt if costumer asks?",
                "target_tables": ["retail_business_sales_inventory_business_faq"],
                "expected_tools": ["search_excel_free_text"],
                "expected_row_ids": [2],
                "expected_output": (
                    "The regional manager must approve discounts above 10%."
                )
            },
            # 8. Typo Perturbation on Refund Delay
            {
                "id": "TC_SEM_008",
                "category": TestCaseCategory.EXCEL_SEMANTIC_QUALITATIVE,
                "difficulty": QueryDifficulty.HARD,
                "query_pattern": QueryPattern.EXCEL_FREE_TEXT,
                "input": "how mny days for refnd to show up in bank?",
                "target_tables": ["retail_business_sales_inventory_business_faq"],
                "expected_tools": ["search_excel_free_text"],
                "expected_row_ids": [1],
                "expected_output": (
                    "Approved refunds generally appear within 5–7 business days, depending on the payment provider."
                )
            },
            # 9. Return Window Query (FAQ row 6)
            {
                "id": "TC_SEM_009",
                "category": TestCaseCategory.EXCEL_SEMANTIC_QUALITATIVE,
                "difficulty": QueryDifficulty.EASY,
                "query_pattern": QueryPattern.EXCEL_FREE_TEXT,
                "input": "What is the official return window for unused retail products?",
                "target_tables": ["retail_business_sales_inventory_business_faq"],
                "expected_tools": ["search_excel_free_text"],
                "expected_row_ids": [6],
                "expected_output": (
                    "Eligible unused products with a receipt may be returned within 14 days."
                )
            },
            # 10. Cancellation Prohibition (FAQ row 4)
            {
                "id": "TC_SEM_010",
                "category": TestCaseCategory.EXCEL_SEMANTIC_QUALITATIVE,
                "difficulty": QueryDifficulty.MEDIUM,
                "query_pattern": QueryPattern.EXCEL_FREE_TEXT,
                "input": "Can an order be cancelled after it has been shipped to customer?",
                "target_tables": ["retail_business_sales_inventory_business_faq"],
                "expected_tools": ["search_excel_free_text"],
                "expected_row_ids": [4],
                "expected_output": (
                    "No. Shipped orders must follow the return process; only unshipped orders can be cancelled."
                )
            }
        ]

        test_cases: List[GoldenTestCase] = []
        for d in definitions:
            tc = GoldenTestCase(
                id=d["id"],
                category=d["category"],
                difficulty=d["difficulty"],
                query_pattern=d["query_pattern"],
                input=d["input"],
                target_tables=d["target_tables"],
                expected_tools=d["expected_tools"],
                expected_chunk_ids=[],
                expected_row_ids=d["expected_row_ids"],
                expected_sql=None,
                expected_result=None,
                expected_output=d["expected_output"],
                context=[f"Table: {', '.join(d['target_tables'])}, Target Row IDs: {d['expected_row_ids']}"],
                must_abstain=False,
                evaluation_metrics=["row_hit_rate_at_5", "row_mrr_at_5", "precision_at_k", "recall_at_k"]
            )
            test_cases.append(tc)

        return test_cases
