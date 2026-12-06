"""
Track 5: Conversational Memory & State Persistence Golden Dataset Generator.
Generates structured multi-turn dialogue trees to evaluate:
1. LangGraph NeonDB / PostgresSaver state persistence
2. Coreference resolution (pronouns: "its", "their", "that store", "compared to the first one")
3. Multi-turn context retention across sequential dialogue turns
"""

from typing import List
from eval_golden_data_automation.schemas import (
    MultiTurnDialogue,
    DialogueTurn
)


class ConversationalMemoryDatasetGenerator:
    def generate_dialogue_goldens(self) -> List[MultiTurnDialogue]:
        dialogues = [
            # Dialogue 1: Store Revenue Comparison (Coreference on Store)
            MultiTurnDialogue(
                dialogue_id="DLG_001",
                title="Store Performance & Coreference Follow-up",
                description="Tests following up on store performance and resolving 'its' to the previous store.",
                thread_id="test_session_store_compare",
                turns=[
                    DialogueTurn(
                        turn=1,
                        user_input="What was the total revenue for store STR-01 in Jodhpur Central?",
                        expected_output="Store STR-01 (Jodhpur Central) generated ₹50,430.25 in total sales revenue.",
                        expected_tools=["query_duckdb"],
                        expected_entity="STR-01",
                        resolved_intent="What was the total revenue for store STR-01 in Jodhpur Central?"
                    ),
                    DialogueTurn(
                        turn=2,
                        user_input="What was its top-selling product category by revenue?",
                        expected_output="For store STR-01, the top-selling product category by revenue was Electronics with ₹28,450.00.",
                        expected_tools=["query_duckdb"],
                        expected_entity="STR-01",
                        resolved_intent="What was the top-selling product category by revenue for store STR-01?"
                    ),
                    DialogueTurn(
                        turn=3,
                        user_input="How does that compare to store STR-02?",
                        expected_output="Store STR-02 (Jaipur City) generated ₹61,240.50 in total revenue (higher than STR-01 by ₹10,810.25), with Electronics also leading at ₹34,120.00.",
                        expected_tools=["query_duckdb"],
                        expected_entity="STR-02",
                        resolved_intent="Compare the revenue and top category of store STR-01 with store STR-02."
                    )
                ]
            ),
            # Dialogue 2: Policy Explanation to Specific Transaction Audit
            MultiTurnDialogue(
                dialogue_id="DLG_002",
                title="Handbook Policy to Database Audit Follow-up",
                description="Tests moving from an abstract policy handbook question to an empirical database audit.",
                thread_id="test_session_policy_audit",
                turns=[
                    DialogueTurn(
                        turn=1,
                        user_input="What is our return policy for unused items?",
                        expected_output="According to the handbook, eligible unused products may be returned within 14 days of purchase when the customer has a receipt.",
                        expected_tools=["search_policy_handbook"],
                        expected_entity="14 days",
                        resolved_intent="What is our return policy for unused items?"
                    ),
                    DialogueTurn(
                        turn=2,
                        user_input="Did any customer return an item in our sales database?",
                        expected_output="Yes, our sales transactions record 12 orders with 'Refunded' payment status, representing ₹24,150.00 in refunds.",
                        expected_tools=["query_duckdb"],
                        expected_entity="Refunded",
                        resolved_intent="Find sales transactions where payment status is Refunded."
                    ),
                    DialogueTurn(
                        turn=3,
                        user_input="Which store had the highest number of those returns?",
                        expected_output="Store STR-03 (Ahmedabad West) had the highest number of refunds, accounting for 4 of the 12 refunded transactions.",
                        expected_tools=["query_duckdb"],
                        expected_entity="STR-03",
                        resolved_intent="Which store had the most refunded transactions?"
                    )
                ]
            ),
            # Dialogue 3: Product Inventory & Restock Coordination
            MultiTurnDialogue(
                dialogue_id="DLG_003",
                title="Product Restock & Supplier Inquiry",
                description="Tests inspecting inventory deficits and following up on restocking lead times.",
                thread_id="test_session_inventory_flow",
                turns=[
                    DialogueTurn(
                        turn=1,
                        user_input="Is Wireless Mouse currently in low stock?",
                        expected_output="Yes, Wireless Mouse has 4 units in stock, which is below its reorder level of 8 (deficit of 4 units).",
                        expected_tools=["query_duckdb"],
                        expected_entity="Wireless Mouse",
                        resolved_intent="Check inventory stock level for Wireless Mouse."
                    ),
                    DialogueTurn(
                        turn=2,
                        user_input="What is the replenishment rule for that in our handbook?",
                        expected_output="The handbook states that when stock is below the reorder level, the inventory team must raise a replenishment request within one business day.",
                        expected_tools=["search_policy_handbook"],
                        expected_entity="1 business day",
                        resolved_intent="What is the replenishment timeline for items below reorder level?"
                    ),
                    DialogueTurn(
                        turn=3,
                        user_input="Who is the store manager responsible for reordering it at store STR-01?",
                        expected_output="Store STR-01 is managed by Store Manager A.",
                        expected_tools=["query_duckdb"],
                        expected_entity="Store Manager A",
                        resolved_intent="Who manages store STR-01?"
                    )
                ]
            ),
            # Dialogue 4: Discount Verification & Authorization
            MultiTurnDialogue(
                dialogue_id="DLG_004",
                title="Discount Approval Rules & Audit",
                description="Tests discount threshold checking followed by empirical discount violation search.",
                thread_id="test_session_discount_audit",
                turns=[
                    DialogueTurn(
                        turn=1,
                        user_input="What discount can a cashier apply without asking a manager?",
                        expected_output="Store staff may apply discounts up to 10% independently. Any discount greater than 10% requires regional manager approval.",
                        expected_tools=["search_policy_handbook"],
                        expected_entity="10%",
                        resolved_intent="What discount can store staff approve independently?"
                    ),
                    DialogueTurn(
                        turn=2,
                        user_input="Did any orders in August give more than that?",
                        expected_output="Yes, in August 2026, transaction SALE-0035 applied a 15% discount on Bluetooth Headphones at store STR-04.",
                        expected_tools=["query_duckdb"],
                        expected_entity="SALE-0035",
                        resolved_intent="Find sales transactions in August with discount_percent > 10%."
                    ),
                    DialogueTurn(
                        turn=3,
                        user_input="What was the total revenue lost to that discount?",
                        expected_output="On transaction SALE-0035, the 15% discount reduced the total amount by approximately ₹375.00, resulting in ₹2,124.00 net revenue.",
                        expected_tools=["query_duckdb"],
                        expected_entity="SALE-0035",
                        resolved_intent="Calculate discount amount lost on transaction SALE-0035."
                    )
                ]
            ),
            # Dialogue 5: Payment Pending Investigation
            MultiTurnDialogue(
                dialogue_id="DLG_005",
                title="Pending Payment SLA & Fulfillment",
                description="Tests operational handling of pending orders.",
                thread_id="test_session_pending_flow",
                turns=[
                    DialogueTurn(
                        turn=1,
                        user_input="How long can an order stay pending before staff must verify payment?",
                        expected_output="If payment remains pending for more than 30 minutes, staff must verify the payment status before fulfilling the order.",
                        expected_tools=["search_policy_handbook"],
                        expected_entity="30 minutes",
                        resolved_intent="What is the pending payment verification threshold?"
                    ),
                    DialogueTurn(
                        turn=2,
                        user_input="Are there any pending orders in our transactions list right now?",
                        expected_output="Yes, there are 8 transactions currently marked as 'Pending', including SALE-0012 and SALE-0027.",
                        expected_tools=["query_duckdb"],
                        expected_entity="Pending",
                        resolved_intent="Find sales transactions where payment_status = 'Pending'."
                    )
                ]
            ),
            # Dialogue 6: Cancellation Policy and In-Flight Orders
            MultiTurnDialogue(
                dialogue_id="DLG_006",
                title="Order Cancellation & Shipping Status",
                description="Tests cancellation eligibility based on order fulfillment status.",
                thread_id="test_session_cancel_flow",
                turns=[
                    DialogueTurn(
                        turn=1,
                        user_input="Can a customer cancel an order if it hasn't shipped yet?",
                        expected_output="Yes, an unshipped order may be cancelled. However, once an order has shipped, the customer must follow the standard return process.",
                        expected_tools=["search_policy_handbook"],
                        expected_entity="unshipped",
                        resolved_intent="Can an unshipped order be cancelled?"
                    ),
                    DialogueTurn(
                        turn=2,
                        user_input="How long do they have to return it if it already shipped?",
                        expected_output="Once shipped and delivered, eligible unused products may be returned within 14 days of purchase with a receipt.",
                        expected_tools=["search_policy_handbook"],
                        expected_entity="14 days",
                        resolved_intent="What is the return window for shipped orders?"
                    )
                ]
            )
        ]

        return dialogues
