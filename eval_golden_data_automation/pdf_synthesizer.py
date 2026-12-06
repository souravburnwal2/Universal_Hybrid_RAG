"""
Track 2: PDF Unstructured Golden Dataset Synthesizer using DeepEval.
Extracts policy chunks from PDF via PyMuPDF engine and uses DeepEval's Synthesizer
to generate high-fidelity Q&A test cases with ground-truth `expected_chunk_ids`
specifically enabling measurement of Precision@K, Recall@K, Hit Rate@3, and MRR@3.
"""

import os
from pathlib import Path
from typing import List, Optional
from deepeval.synthesizer import Synthesizer
from deepeval.synthesizer.config import EvolutionConfig
from deepeval.models.llms.openai_model import OpenAIModel

from src.config import settings
from src.core.logging import logger
from eval_golden_data_automation.schemas import (
    GoldenTestCase,
    TestCaseCategory,
    QueryDifficulty,
    QueryPattern
)


class SafeOpenAIModel(OpenAIModel):
    """Disables strict beta schema parsing to prevent recursive token loops."""
    def supports_structured_outputs(self) -> bool:
        return False


class PDFDatasetSynthesizer:
    def __init__(self, pdf_path: Optional[str] = None, model: Optional[str] = None):
        self.pdf_path = Path(pdf_path or (settings.DATA_DIR / "retail_business_handbook.pdf"))
        self.model_name = model or settings.OPENAI_MODEL
        if settings.OPENAI_API_KEY:
            os.environ["OPENAI_API_KEY"] = settings.OPENAI_API_KEY
        os.environ["DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE"] = "180"

    def get_ground_truth_policy_contexts(self) -> List[dict]:
        """
        Returns atomic policy passages mapped to their canonical ChromaDB chunk names.
        """
        return [
            {
                "chunk_id": "retail_business_handbook_p1_text_c3",
                "context": (
                    "Eligible unused products may be returned within 14 days of purchase when the customer has a receipt. "
                    "Store staff should check the purchase date and product condition before approving a return."
                ),
                "topic": "returns_policy"
            },
            {
                "chunk_id": "retail_business_handbook_p1_text_c3",
                "context": (
                    "Approved refunds are sent to the original payment method. Customers should generally allow 5-7 business "
                    "days for the payment provider to reflect the refund."
                ),
                "topic": "refunds_policy"
            },
            {
                "chunk_id": "retail_business_handbook_p1_text_c3",
                "context": (
                    "Store staff may apply discounts up to 10%. A discount greater than 10% requires approval from the "
                    "regional manager before it is promised to a customer."
                ),
                "topic": "discount_authorization"
            },
            {
                "chunk_id": "retail_business_handbook_p1_text_c3",
                "context": (
                    "The Inventory worksheet identifies products whose current stock is below the reorder level. "
                    "When stock is below that threshold, the inventory team should raise a replenishment request within one business day."
                ),
                "topic": "replenishment_trigger"
            },
            {
                "chunk_id": "retail_business_handbook_p1_text_c4",
                "context": (
                    "An unshipped order may be cancelled. Once an order has shipped, the customer must follow the return process. "
                    "If a payment remains pending for more than 30 minutes, staff must verify the payment status before fulfilling the order."
                ),
                "topic": "order_cancellation_and_pending_payment"
            },
            {
                "chunk_id": "retail_business_handbook_p1_text_c2",
                "context": (
                    "Revenue is the amount earned from a sale after discount. Cost is the business's product cost for the quantity sold. "
                    "Profit is revenue minus cost. Gross margin percentage is (selling price - unit cost) / selling price * 100."
                ),
                "topic": "financial_metrics_definitions"
            },
            {
                "chunk_id": "retail_business_handbook_p2_text_c5",
                "context": (
                    "When comparing store revenue, use the Revenue_INR field, which already accounts for transaction discounts. "
                    "Exclude or separately report pending and refunded transactions when the business question calls for completed sales."
                ),
                "topic": "sales_comparison_rules"
            },
            {
                "chunk_id": "retail_business_handbook_p2_text_c6",
                "context": (
                    "If an online order payment has been pending for more than 30 minutes, staff must verify payment status "
                    "with Finance Operations before shipping the order."
                ),
                "topic": "finance_verification"
            }
        ]

    def generate_pdf_goldens(self, max_cases: int = 8) -> List[GoldenTestCase]:
        """
        Uses DeepEval Synthesizer to generate realistic user questions and ground-truth answers
        while tagging each test case with its exact target `expected_chunk_ids`.
        """
        policy_items = self.get_ground_truth_policy_contexts()[:max_cases]
        contexts = [[p["context"]] for p in policy_items]

        logger.info(f"[PDFSynthesizer] Synthesizing {len(contexts)} PDF goldens via DeepEval...")
        model = SafeOpenAIModel(model=self.model_name)
        evo_config = EvolutionConfig(num_evolutions=0)
        synthesizer = Synthesizer(
            model=model,
            async_mode=False,
            evolution_config=evo_config
        )

        raw_goldens = synthesizer.generate_goldens_from_contexts(
            contexts=contexts,
            max_goldens_per_context=1
        )

        test_cases: List[GoldenTestCase] = []
        for i, (g, item) in enumerate(zip(raw_goldens, policy_items), start=1):
            test_id = f"TC_PDF_{i:03d}"
            input_text = getattr(g, "input", "")
            expected_output = getattr(g, "expected_output", "")

            tc = GoldenTestCase(
                id=test_id,
                category=TestCaseCategory.UNSTRUCTURED_POLICY_QA,
                difficulty=QueryDifficulty.MEDIUM,
                query_pattern=QueryPattern.UNSTRUCTURED_RAG,
                input=input_text,
                target_tables=[],
                expected_tools=["search_policy_handbook"],
                expected_chunk_ids=[item["chunk_id"]],
                expected_sql=None,
                expected_result=None,
                expected_output=expected_output,
                context=[item["context"]],
                must_abstain=False,
                evaluation_metrics=[
                    "precision_at_k",
                    "recall_at_k",
                    "mrr_at_k",
                    "hit_rate_at_k",
                    "faithfulness",
                    "answer_relevancy"
                ]
            )
            test_cases.append(tc)
            logger.info(f"[PDFSynthesizer] Created {test_id} -> Chunk: {item['chunk_id']}")

        return test_cases
