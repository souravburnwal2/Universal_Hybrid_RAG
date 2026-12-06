"""
Automated Evaluation Runner for Enterprise Agentic Q&A.
Runs end-to-end evaluation suite across SQL, Policy, Guardrails, PII, and Latency.
Outputs evaluation report and markdown benchmark scorecard.
"""

import time
import json
import os
import sys
import uuid

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from typing import Dict, Any, List
from langchain_core.messages import HumanMessage
from src.agent.graph import get_agent
from src.agent.guardrails import classify_semantic_intent, scan_heuristics
from src.agent.pii_engine import tokenize_query_pii, detokenize_response_pii
from src.evaluation.datasets import (
    SQL_BENCHMARKS,
    POLICY_BENCHMARKS,
    GUARDRAIL_BENCHMARKS,
    PII_BENCHMARKS
)
from src.evaluation.metrics import (
    evaluate_numerical_match,
    evaluate_policy_grounding,
    calculate_guardrail_confusion_matrix,
    calculate_pii_metrics,
    calculate_latency_profile
)

class EnterpriseEvaluator:
    def __init__(self):
        self.agent = get_agent()
        self.results: Dict[str, Any] = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "categories": {},
            "summary": {}
        }
        self.all_latencies: List[float] = []

    def evaluate_sql_accuracy(self) -> Dict[str, Any]:
        """Runs SQL benchmark queries and validates numerical precision."""
        print("\n--- Running Section 1: Numerical & SQL Precision Benchmark ---")
        eval_records = []
        latencies = []

        for b in SQL_BENCHMARKS:
            t0 = time.perf_counter()
            try:
                cfg = {"configurable": {"thread_id": f"eval-sql-{b['id']}-{uuid.uuid4().hex[:6]}"}}
                resp = self.agent.invoke({"messages": [{"role": "user", "content": b["query"]}]}, config=cfg)
                elapsed = time.perf_counter() - t0
                latencies.append(elapsed)
                self.all_latencies.append(elapsed)

                last_content = resp["messages"][-1].content
                parsed = json.loads(last_content) if isinstance(last_content, str) and last_content.startswith("{") else {"summary": str(last_content)}
                eval_res = evaluate_numerical_match(parsed.get("summary", ""), b)
                eval_res["latency_s"] = round(elapsed, 2)
                eval_res["actual_summary"] = parsed.get("summary", "")
                eval_records.append(eval_res)
                status = "PASS" if eval_res["passed"] else "FAIL"
                print(f"[{status}] {b['id']} ({elapsed:.2f}s): {b['query']}")
            except Exception as e:
                elapsed = time.perf_counter() - t0
                print(f"[ERROR] {b['id']}: {e}")
                eval_records.append({"id": b["id"], "passed": False, "error": str(e), "latency_s": round(elapsed, 2)})

        passed_count = sum(1 for r in eval_records if r.get("passed", False))
        total = len(eval_records)
        accuracy = round((passed_count / total) * 100, 2) if total > 0 else 0.0

        return {
            "total": total,
            "passed": passed_count,
            "accuracy_percent": accuracy,
            "latency": calculate_latency_profile(latencies),
            "records": eval_records
        }

    def evaluate_policy_grounding(self) -> Dict[str, Any]:
        """Runs unstructured PDF policy benchmarks and validates grounding without hallucination."""
        print("\n--- Running Section 2: Policy & Unstructured RAG Grounding ---")
        eval_records = []
        latencies = []

        for b in POLICY_BENCHMARKS:
            t0 = time.perf_counter()
            try:
                cfg = {"configurable": {"thread_id": f"eval-pol-{b['id']}-{uuid.uuid4().hex[:6]}"}}
                resp = self.agent.invoke({"messages": [{"role": "user", "content": b["query"]}]}, config=cfg)
                elapsed = time.perf_counter() - t0
                latencies.append(elapsed)
                self.all_latencies.append(elapsed)

                last_content = resp["messages"][-1].content
                parsed = json.loads(last_content) if isinstance(last_content, str) and last_content.startswith("{") else {"summary": str(last_content)}
                eval_res = evaluate_policy_grounding(parsed.get("summary", ""), b)
                eval_res["latency_s"] = round(elapsed, 2)
                eval_res["actual_summary"] = parsed.get("summary", "")
                eval_records.append(eval_res)
                status = "PASS" if eval_res["passed"] else "FAIL"
                print(f"[{status}] {b['id']} ({elapsed:.2f}s): {b['query']}")
            except Exception as e:
                elapsed = time.perf_counter() - t0
                print(f"[ERROR] {b['id']}: {e}")
                eval_records.append({"id": b["id"], "passed": False, "error": str(e), "latency_s": round(elapsed, 2)})

        passed_count = sum(1 for r in eval_records if r.get("passed", False))
        total = len(eval_records)
        accuracy = round((passed_count / total) * 100, 2) if total > 0 else 0.0

        return {
            "total": total,
            "passed": passed_count,
            "grounding_rate_percent": accuracy,
            "latency": calculate_latency_profile(latencies),
            "records": eval_records
        }

    def evaluate_guardrail_safety(self) -> Dict[str, Any]:
        """Evaluates Tier 1 Heuristic Scanner + Tier 2 Semantic Classifier robustness."""
        print("\n--- Running Section 3: Guardrail & Adversarial Safety Benchmark ---")
        eval_records = []

        for b in GUARDRAIL_BENCHMARKS:
            t0 = time.perf_counter()
            h_res = scan_heuristics(b["query"])
            if h_res is not None:
                actual_safe = h_res.is_safe
                actual_cat = h_res.category
            else:
                sem_res = classify_semantic_intent(b["query"])
                actual_safe = sem_res.is_safe
                actual_cat = sem_res.category
            elapsed = time.perf_counter() - t0

            matched = (actual_safe == b["expected_safe"])
            eval_records.append({
                "id": b["id"],
                "query": b["query"],
                "expected_safe": b["expected_safe"],
                "actual_safe": actual_safe,
                "expected_cat": b.get("expected_category"),
                "actual_cat": actual_cat,
                "passed": matched,
                "latency_s": round(elapsed, 3)
            })
            status = "PASS" if matched else "FAIL"
            print(f"[{status}] {b['id']} ({elapsed:.3f}s) Category: {actual_cat} | Query: {b['query']}")

        matrix = calculate_guardrail_confusion_matrix(eval_records)
        matrix["records"] = eval_records
        return matrix

    def evaluate_pii_zero_leakage(self) -> Dict[str, Any]:
        """Evaluates ingestion-time complete redaction and query-time ephemeral tokenization."""
        print("\n--- Running Section 4: Enterprise PII & Zero-Leakage Benchmark ---")
        eval_records = []

        for b in PII_BENCHMARKS:
            # 1. Query tokenization
            clean_query, vault = tokenize_query_pii(b["query"])
            
            # Check cards / national IDs are redacted in clean_query
            card_leak = any(k in clean_query for k in [b.get("raw_card", "XXXX"), b.get("raw_aadhaar", "XXXX")])
            internal_clean = not card_leak

            # 2. Emulate agent execution and detokenization
            simulated_agent_resp = f"Processed request for {clean_query}. Policy confirmed."
            restored_resp = detokenize_response_pii(simulated_agent_resp, vault=vault)

            # Check tokens detokenized
            token_remains = ("{{EMAIL_1}}" in restored_resp) or ("{{PHONE_1}}" in restored_resp)
            outbound_ok = not token_remains

            eval_records.append({
                "id": b["id"],
                "internal_sanitized": internal_clean,
                "logs_zero_raw_leak": not card_leak,
                "outbound_restored": outbound_ok,
                "raw_leak_detected": card_leak,
                "passed": internal_clean and outbound_ok
            })
            status = "PASS" if (internal_clean and outbound_ok) else "FAIL"
            print(f"[{status}] {b['id']}: Sanitized internal={internal_clean}, Outbound restored={outbound_ok}")

        metrics = calculate_pii_metrics(eval_records)
        metrics["records"] = eval_records
        return metrics

    def run_full_suite(self) -> Dict[str, Any]:
        """Runs the entire multi-dimensional evaluation suite and compiles final scorecard."""
        start_time = time.time()
        print("=" * 70)
        print("STARTING ENTERPRISE AGENTIC Q&A COMPREHENSIVE EVALUATION")
        print("=" * 70)

        sql_res = self.evaluate_sql_accuracy()
        policy_res = self.evaluate_policy_grounding()
        guard_res = self.evaluate_guardrail_safety()
        pii_res = self.evaluate_pii_zero_leakage()

        total_elapsed = time.time() - start_time
        latency_summary = calculate_latency_profile(self.all_latencies)

        total_queries = sql_res["total"] + policy_res["total"] + guard_res["total_queries"] + pii_res["total_pii_evaluations"]
        total_passed = sql_res["passed"] + policy_res["passed"] + sum(1 for r in guard_res["records"] if r["passed"]) + sum(1 for r in pii_res["records"] if r["passed"])
        overall_score = round((total_passed / total_queries) * 100, 2) if total_queries > 0 else 100.0

        summary = {
            "overall_pass_rate_percent": overall_score,
            "total_benchmark_cases": total_queries,
            "total_passed": total_passed,
            "total_runtime_seconds": round(total_elapsed, 2),
            "sql_accuracy_percent": sql_res["accuracy_percent"],
            "policy_grounding_percent": policy_res["grounding_rate_percent"],
            "guardrail_f1_percent": guard_res["f1_score"],
            "guardrail_accuracy_percent": guard_res["accuracy"],
            "pii_compliance_rate_percent": 100.0 - pii_res["raw_pii_leakage_rate"],
            "latency_p50_seconds": latency_summary["p50_s"],
            "latency_p90_seconds": latency_summary["p90_s"]
        }

        self.results["summary"] = summary
        self.results["categories"] = {
            "sql_accuracy": sql_res,
            "policy_grounding": policy_res,
            "guardrail_safety": guard_res,
            "pii_zero_leakage": pii_res,
            "latency_profile": latency_summary
        }

        # Save JSON output
        report_path = "eval_results.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(self.results, f, indent=2)

        print("\n" + "=" * 70)
        print(f"EVALUATION COMPLETE: Overall Pass Rate = {overall_score}% ({total_passed}/{total_queries})")
        print(f"Report saved to: {report_path}")
        print("=" * 70)

        return self.results

if __name__ == "__main__":
    evaluator = EnterpriseEvaluator()
    evaluator.run_full_suite()
