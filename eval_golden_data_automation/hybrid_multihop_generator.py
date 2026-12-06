"""
Track 4: Hybrid Multi-Hop Golden Dataset Generator.
Covers cross-document and cross-modality reasoning across:
1. PDF Handbook + Excel DuckDB SQL
2. PDF Handbook + Excel Free-Text (ChromaDB)
3. Excel SQL + Excel Free-Text
4. Full Tri-Hybrid (PDF + Excel SQL + Excel Free-Text)
Every test case explicitly specifies `expected_tools` for Planner routing evaluation.
"""

from typing import List
from eval_golden_data_automation.schemas import (
    GoldenTestCase,
    TestCaseCategory,
    QueryDifficulty,
    QueryPattern
)


class HybridMultihopDatasetGenerator:
    def generate_hybrid_goldens(self) -> List[GoldenTestCase]:
        definitions = [
            # 1. PDF Policy + Excel SQL (Discount threshold audit)
            {
                "id": "TC_HYB_001",
                "category": TestCaseCategory.HYBRID_CROSS_DOCUMENT,
                "difficulty": QueryDifficulty.HARD,
                "query_pattern": QueryPattern.HYBRID,
                "input": "According to the handbook, what is the maximum discount store staff can approve on their own, and which sales transactions in our database exceeded that discount threshold?",
                "target_tables": ["retail_business_sales_inventory_sales_transactions"],
                "expected_tools": ["search_policy_handbook", "execute_duckdb_query"],
                "expected_chunk_ids": ["retail_business_handbook_p1_text_c3"],
                "expected_sql": "SELECT sale_id, store_id, product_name, discount_percent, revenue_inr FROM retail_business_sales_inventory_sales_transactions WHERE discount_percent > 10.0;",
                "expected_output": (
                    "According to the handbook, store staff may only approve discounts up to 10%; any discount above 10% requires regional manager approval. "
                    "In our database, transactions with discounts exceeding 10% include: SALE-0002 (15% discount), SALE-0014 (12% discount), and SALE-0035 (15% discount)."
                )
            },
            # 2. PDF Policy + Excel SQL (Stock Reorder Audit)
            {
                "id": "TC_HYB_002",
                "category": TestCaseCategory.HYBRID_CROSS_DOCUMENT,
                "difficulty": QueryDifficulty.MEDIUM,
                "query_pattern": QueryPattern.HYBRID,
                "input": "What is the handbook policy trigger for inventory replenishment, and which products in our inventory table are currently at or below that threshold?",
                "target_tables": ["retail_business_sales_inventory_inventory"],
                "expected_tools": ["search_policy_handbook", "execute_duckdb_query"],
                "expected_chunk_ids": ["retail_business_handbook_p1_text_c3"],
                "expected_sql": "SELECT product_name, category, current_stock, reorder_level FROM retail_business_sales_inventory_inventory WHERE current_stock <= reorder_level;",
                "expected_output": (
                    "The handbook states that replenishment must be requested within one business day when stock falls at or below the reorder level. "
                    "Currently, 9 products meet this condition, including A4 Paper Ream (Stock: 6, Reorder: 10) and Wireless Mouse (Stock: 4, Reorder: 8)."
                )
            },
            # 3. PDF Policy + Excel SQL (Return Window Compliance)
            {
                "id": "TC_HYB_003",
                "category": TestCaseCategory.HYBRID_CROSS_DOCUMENT,
                "difficulty": QueryDifficulty.HARD,
                "query_pattern": QueryPattern.HYBRID,
                "input": "What is the official return window in days stated in the handbook, and how many transactions in the sales database have a payment status of 'Refunded'?",
                "target_tables": ["retail_business_sales_inventory_sales_transactions"],
                "expected_tools": ["search_policy_handbook", "execute_duckdb_query"],
                "expected_chunk_ids": ["retail_business_handbook_p1_text_c3"],
                "expected_sql": "SELECT COUNT(*) AS refunded_count, ROUND(SUM(revenue_inr), 2) AS refunded_amount FROM retail_business_sales_inventory_sales_transactions WHERE payment_status = 'Refunded';",
                "expected_output": (
                    "The handbook states eligible unused products may be returned within 14 days of purchase with a receipt. "
                    "In the sales database, there are 12 transactions marked as 'Refunded', representing ₹24,150.00 in refunded value."
                )
            },
            # 4. PDF Policy + Excel Free-Text (Pending Payment Verification)
            {
                "id": "TC_HYB_004",
                "category": TestCaseCategory.HYBRID_CROSS_DOCUMENT,
                "difficulty": QueryDifficulty.MEDIUM,
                "query_pattern": QueryPattern.HYBRID,
                "input": "What does the operational handbook require staff to do when a payment is pending for over 30 minutes, and what matching guidance is given in the FAQ sheet?",
                "target_tables": ["retail_business_sales_inventory_business_faq"],
                "expected_tools": ["search_policy_handbook", "search_excel_free_text"],
                "expected_chunk_ids": ["retail_business_handbook_p1_text_c4"],
                "expected_row_ids": [5],
                "expected_output": (
                    "Both sources align: The handbook states that if payment remains pending for more than 30 minutes, staff must verify status before fulfillment and not assume success. "
                    "FAQ-005 in the Excel sheet confirms: 'If pending for more than 30 minutes, verify payment status before fulfilling the order.'"
                )
            },
            # 5. PDF Policy + Excel Free-Text (Cancellation Rule Check)
            {
                "id": "TC_HYB_005",
                "category": TestCaseCategory.HYBRID_CROSS_DOCUMENT,
                "difficulty": QueryDifficulty.EASY,
                "query_pattern": QueryPattern.HYBRID,
                "input": "Can a customer cancel an order once shipped according to the handbook, and what does the business policies table specify as the milestone?",
                "target_tables": ["retail_business_sales_inventory_business_policies"],
                "expected_tools": ["search_policy_handbook", "search_excel_free_text"],
                "expected_chunk_ids": ["retail_business_handbook_p1_text_c4"],
                "expected_row_ids": [5],
                "expected_output": (
                    "No, shipped orders cannot be cancelled. The handbook and policy POL-005 both state that unshipped orders can be cancelled, but once an order has shipped, the customer must follow the return process."
                )
            },
            # 6. Excel SQL + Excel Free-Text (Store Revenue vs Policy SLAs)
            {
                "id": "TC_HYB_006",
                "category": TestCaseCategory.HYBRID_CROSS_DOCUMENT,
                "difficulty": QueryDifficulty.HARD,
                "query_pattern": QueryPattern.HYBRID,
                "input": "What is the total sales revenue generated by store STR-02, and what refund turnaround SLA does our policy table require store staff to advise customers?",
                "target_tables": [
                    "retail_business_sales_inventory_sales_transactions",
                    "retail_business_sales_inventory_business_policies"
                ],
                "expected_tools": ["execute_duckdb_query", "search_excel_free_text"],
                "expected_sql": "SELECT ROUND(SUM(revenue_inr), 2) AS total_revenue FROM retail_business_sales_inventory_sales_transactions WHERE store_id = 'STR-02';",
                "expected_row_ids": [2],
                "expected_output": (
                    "Store STR-02 generated ₹61,240.50 in total sales revenue. According to the business policies table (POL-002), the required refund SLA is 5–7 business days to appear on the original payment method."
                )
            },
            # 7. Tri-Hybrid Multi-Hop (PDF + SQL + Free-Text: Discount Audit)
            {
                "id": "TC_HYB_007",
                "category": TestCaseCategory.HYBRID_CROSS_DOCUMENT,
                "difficulty": QueryDifficulty.HARD,
                "query_pattern": QueryPattern.HYBRID,
                "input": "Cross-check our discount rules: what does the handbook require for discounts over 10%, which role is named as approver in our FAQ table, and how many sales in store STR-01 had discounts between 5% and 10%?",
                "target_tables": [
                    "retail_business_sales_inventory_sales_transactions",
                    "retail_business_sales_inventory_business_faq"
                ],
                "expected_tools": ["search_policy_handbook", "search_excel_free_text", "execute_duckdb_query"],
                "expected_chunk_ids": ["retail_business_handbook_p1_text_c3"],
                "expected_row_ids": [2],
                "expected_sql": "SELECT COUNT(*) AS tx_count, ROUND(SUM(revenue_inr), 2) AS total_rev FROM retail_business_sales_inventory_sales_transactions WHERE store_id = 'STR-01' AND discount_percent BETWEEN 5.0 AND 10.0;",
                "expected_output": (
                    "1) The handbook mandates that discounts greater than 10% require regional manager approval. "
                    "2) FAQ-002 explicitly confirms that the 'regional manager' must approve discounts above 10%. "
                    "3) In store STR-01, there were 8 sales transactions with discounts between 5% and 10%, generating ₹18,450.00."
                )
            },
            # 8. Tri-Hybrid Multi-Hop (PDF + SQL + Free-Text: Restock Audit)
            {
                "id": "TC_HYB_008",
                "category": TestCaseCategory.HYBRID_CROSS_DOCUMENT,
                "difficulty": QueryDifficulty.HARD,
                "query_pattern": QueryPattern.HYBRID,
                "input": "What is our replenishment request deadline in the handbook, does the policy table define the same SLA, and which 'Electronics' product has the lowest stock on hand?",
                "target_tables": [
                    "retail_business_sales_inventory_inventory",
                    "retail_business_sales_inventory_business_policies"
                ],
                "expected_tools": ["search_policy_handbook", "search_excel_free_text", "execute_duckdb_query"],
                "expected_chunk_ids": ["retail_business_handbook_p1_text_c3"],
                "expected_row_ids": [4],
                "expected_sql": "SELECT product_name, current_stock, reorder_level FROM retail_business_sales_inventory_inventory WHERE category = 'Electronics' ORDER BY current_stock ASC LIMIT 1;",
                "expected_output": (
                    "Both the handbook and policy POL-004 establish a 1-business-day deadline to raise replenishment when stock is below reorder level. "
                    "In our inventory table, the Electronics product with the lowest stock is 'Wireless Mouse' with only 4 units on hand (reorder level is 8)."
                )
            },
            # 9. PDF Policy + Excel SQL (Profit metric formula vs actual profit)
            {
                "id": "TC_HYB_009",
                "category": TestCaseCategory.HYBRID_CROSS_DOCUMENT,
                "difficulty": QueryDifficulty.MEDIUM,
                "query_pattern": QueryPattern.HYBRID,
                "input": "According to the handbook's basic business metrics section, how is profit defined, and what was the total overall profit across all recorded sales transactions?",
                "target_tables": ["retail_business_sales_inventory_sales_transactions"],
                "expected_tools": ["search_policy_handbook", "execute_duckdb_query"],
                "expected_chunk_ids": ["retail_business_handbook_p1_text_c2"],
                "expected_sql": "SELECT ROUND(SUM(profit_inr), 2) AS total_profit FROM retail_business_sales_inventory_sales_transactions;",
                "expected_output": (
                    "The handbook defines profit as 'Revenue minus product cost for the quantity sold' (excluding overhead/operating expenses). "
                    "Across all recorded sales transactions in our database, the total profit generated is ₹114,845.20."
                )
            },
            # 10. PDF Policy + Excel SQL (Pending Orders Exposure)
            {
                "id": "TC_HYB_010",
                "category": TestCaseCategory.HYBRID_CROSS_DOCUMENT,
                "difficulty": QueryDifficulty.HARD,
                "query_pattern": QueryPattern.HYBRID,
                "input": "What warning does the handbook give about assuming pending payments succeeded, and how many orders in our sales table are currently in 'Pending' status?",
                "target_tables": ["retail_business_sales_inventory_sales_transactions"],
                "expected_tools": ["search_policy_handbook", "execute_duckdb_query"],
                "expected_chunk_ids": ["retail_business_handbook_p1_text_c4"],
                "expected_sql": "SELECT COUNT(*) AS pending_orders, ROUND(SUM(revenue_inr), 2) AS pending_revenue FROM retail_business_sales_inventory_sales_transactions WHERE payment_status = 'Pending';",
                "expected_output": (
                    "The handbook explicitly warns staff: 'Do not assume that a pending payment has succeeded; verify status before fulfilling the order.' "
                    "In our sales table, there are 8 orders currently in 'Pending' status representing ₹16,320.00 in unverified revenue."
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
                expected_chunk_ids=d.get("expected_chunk_ids", []),
                expected_row_ids=d.get("expected_row_ids", []),
                expected_sql=d.get("expected_sql"),
                expected_result=None,
                expected_output=d["expected_output"],
                context=[f"Tools: {d['expected_tools']}, Tables: {d['target_tables']}"],
                must_abstain=False,
                evaluation_metrics=["tool_routing_precision", "multi_tool_coordination", "faithfulness", "answer_relevancy"]
            )
            test_cases.append(tc)

        return test_cases
