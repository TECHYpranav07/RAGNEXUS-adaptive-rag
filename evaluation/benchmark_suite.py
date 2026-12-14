"""4-Way Retrieval Benchmark Suite for RAGNEXUS.

Executes a fair, standardized comparison of all four retrieval strategies:
  1. Vector Retrieval (Semantic dense search via FAISS)
  2. BM25 Retrieval (Keyword sparse search via Rank-BM25)
  3. PageIndex Retrieval (Structure-aware outline & page navigation)
  4. Hybrid Retrieval (Reciprocal Rank Fusion k=60)

Evaluates identical questions under standardized top_k and model settings,
measuring latency, chunk counts, source precision, and grounding without
fabricating scores.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple
from langchain_core.documents import Document

from evaluation.metrics import EvaluationMetrics
from llm.groq_llm import generate_answer
from workflow.router import route_query_strategy


class FourWayBenchmarkRunner:
    """Benchmark runner comparing Vector, BM25, PageIndex, and Hybrid retrieval."""

    STRATEGIES = ["vector", "bm25", "pageindex", "hybrid"]

    def __init__(
        self,
        semantic_retriever: Any = None,
        keyword_retriever: Any = None,
        pageindex_retriever: Any = None,
        hybrid_retriever: Any = None,
        llm: Any = None,
        top_k: int = 5,
    ) -> None:
        self.semantic_retriever = semantic_retriever
        self.keyword_retriever = keyword_retriever
        self.pageindex_retriever = pageindex_retriever
        self.hybrid_retriever = hybrid_retriever
        self.llm = llm
        self.top_k = top_k

    def run_strategy_retrieval(
        self,
        strategy: str,
        query: str,
    ) -> Tuple[List[Dict[str, Any]], float, Optional[str]]:
        """Run single retrieval strategy, capturing results, latency, and errors."""
        start_t = time.time()
        error = None
        chunks: List[Dict[str, Any]] = []

        try:
            if strategy == "vector":
                if self.semantic_retriever:
                    chunks = self.semantic_retriever.retrieve(query, top_k=self.top_k)
                else:
                    error = "Semantic retriever not configured"

            elif strategy == "bm25":
                if self.keyword_retriever:
                    chunks = self.keyword_retriever.retrieve(query, top_k=self.top_k)
                else:
                    error = "Keyword retriever not configured"

            elif strategy == "pageindex":
                if self.pageindex_retriever:
                    chunks = self.pageindex_retriever.retrieve(query, top_k=self.top_k)
                else:
                    error = "PageIndex retriever not configured"

            elif strategy == "hybrid":
                if self.hybrid_retriever:
                    raw_res = self.hybrid_retriever.retrieve(query, top_k_final=self.top_k)
                    chunks = raw_res[0] if isinstance(raw_res, tuple) else raw_res
                else:
                    error = "Hybrid retriever not configured"

            else:
                error = f"Unknown strategy: '{strategy}'"

        except Exception as exc:
            error = str(exc)

        elapsed_ms = round((time.time() - start_t) * 1000.0, 2)
        return chunks, elapsed_ms, error

    def run_benchmark(
        self,
        test_cases: List[Dict[str, Any]],
        generate_answers: bool = False,
    ) -> Dict[str, Any]:
        """Run full 4-way benchmark across all test cases.

        Args:
            test_cases: List of dicts containing 'question' and optional ground truth /
                        deterministic expected_chunk_ids, expected_pages, expected_terms,
                        expected_strategy.
            generate_answers: If True and LLM is present, generate answers for each strategy.

        Returns:
            Dictionary containing per_test_case records, per_strategy summary, routing_summary, and metadata.
        """
        if not test_cases:
            raise ValueError("Test cases list must not be empty.")

        benchmark_results: List[Dict[str, Any]] = []
        strategy_eval_records: Dict[str, List[Dict[str, Any]]] = {s: [] for s in self.STRATEGIES}
        routing_records: List[Dict[str, Any]] = []

        for case_idx, item in enumerate(test_cases, start=1):
            question = item.get("question", "")
            ground_truth = item.get("ground_truth", "")
            reference_answer = item.get("reference_answer") or ground_truth
            expected_chunk_ids = item.get("expected_chunk_ids")
            expected_pages = item.get("expected_pages")
            expected_terms = item.get("expected_terms")
            category = item.get("category")
            expected_strategy = item.get("expected_strategy") or (
                category if category in self.STRATEGIES else None
            )

            case_entry: Dict[str, Any] = {
                "case_id": item.get("case_id", case_idx),
                "question": question,
                "ground_truth": ground_truth,
                "category": category,
                "expected_strategy": expected_strategy,
                "strategies": {},
            }

            if expected_strategy:
                routed_strat, route_reason, route_conf = route_query_strategy(
                    question,
                    use_memory=False,
                    pageindex_retriever=self.pageindex_retriever,
                )
                route_rec = {
                    "expected_strategy": expected_strategy,
                    "routed_strategy": routed_strat,
                    "correct": routed_strat == expected_strategy,
                    "confidence": route_conf,
                    "reason": route_reason,
                }
                case_entry["routing"] = route_rec
                routing_records.append(route_rec)

            for strategy in self.STRATEGIES:
                chunks, ret_time, error = self.run_strategy_retrieval(strategy, question)

                answer = ""
                gen_time = 0.0
                gen_ok = False
                gen_error: Optional[str] = None

                if generate_answers and self.llm and not error and chunks:
                    try:
                        context_docs = [c["document"] for c in chunks if "document" in c]
                        ans, g_time = generate_answer(question, context_docs, self.llm)
                        answer = ans
                        gen_time = g_time
                        gen_ok = True
                    except Exception as exc:
                        gen_error = str(exc)
                        answer = f"Generation error: {exc}"

                eval_res = EvaluationMetrics.evaluate_case(
                    question=question,
                    retrieved_chunks=chunks if not error else [],
                    generated_answer=answer if gen_ok else "",
                    reference_answer=reference_answer,
                    expected_chunk_ids=expected_chunk_ids,
                    expected_pages=expected_pages,
                    expected_terms=expected_terms,
                    k=self.top_k,
                )
                if gen_error is not None:
                    eval_res["answer_precision"] = 0.0
                    eval_res["answer_recall"] = 0.0
                    eval_res["answer_correctness"] = 0.0
                    eval_res["faithfulness"] = 0.0
                strategy_eval_records[strategy].append(eval_res)

                sources = list({
                    c["document"].metadata.get("source", "Unknown")
                    for c in chunks
                    if "document" in c and hasattr(c["document"], "metadata")
                })

                case_entry["strategies"][strategy] = {
                    "num_chunks": len(chunks),
                    "retrieval_time_ms": ret_time,
                    "generation_time_ms": gen_time,
                    "total_time_ms": round(ret_time + gen_time, 2),
                    "sources": sources,
                    "ground_truth_overlap": eval_res["ground_truth_overlap"],
                    "precision_at_k": eval_res["precision_at_k"],
                    "recall_at_k": eval_res["recall_at_k"],
                    "f1_at_k": eval_res["f1_at_k"],
                    "mrr": eval_res["mrr"],
                    "page_f1": eval_res["page_f1"],
                    "fact_precision": eval_res["fact_precision"],
                    "fact_recall": eval_res["fact_recall"],
                    "fact_f1": eval_res["fact_f1"],
                    "answer_correctness": eval_res["answer_correctness"],
                    "faithfulness": eval_res["faithfulness"],
                    "answer": answer,
                    "error": error,
                    "generation_error": gen_error,
                    "chunks_preview": [
                        {
                            "text": c["document"].page_content[:120] + "..." if "document" in c else "",
                            "source": c["document"].metadata.get("source", "") if "document" in c else "",
                            "score": c.get("score", 0.0),
                        }
                        for c in chunks[:3]
                    ],
                }

            benchmark_results.append(case_entry)

        # Build summary statistics
        summary: Dict[str, Any] = {}
        for strategy in self.STRATEGIES:
            latencies = [
                r["strategies"][strategy]["retrieval_time_ms"]
                for r in benchmark_results
                if r["strategies"][strategy]["error"] is None
            ]
            chunk_counts = [
                r["strategies"][strategy]["num_chunks"]
                for r in benchmark_results
            ]
            error_count = sum(
                1 for r in benchmark_results if r["strategies"][strategy]["error"] is not None
            )
            gen_error_count = sum(
                1 for r in benchmark_results if r["strategies"][strategy].get("generation_error") is not None
            )
            successful_runs = sum(
                1
                for r in benchmark_results
                if r["strategies"][strategy]["error"] is None
                and r["strategies"][strategy].get("generation_error") is None
            )
            agg_eval = EvaluationMetrics.aggregate(strategy_eval_records[strategy])

            summary[strategy] = {
                "avg_retrieval_time_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
                "avg_chunks_retrieved": round(sum(chunk_counts) / len(chunk_counts), 2) if chunk_counts else 0.0,
                "avg_ground_truth_overlap": agg_eval["ground_truth_overlap"] or 0.0,
                "avg_precision_at_k": agg_eval["precision_at_k"],
                "avg_recall_at_k": agg_eval["recall_at_k"],
                "avg_f1_at_k": agg_eval["f1_at_k"],
                "avg_mrr": agg_eval["mrr"],
                "avg_page_f1": agg_eval["page_f1"],
                "avg_fact_precision": agg_eval["fact_precision"],
                "avg_fact_recall": agg_eval["fact_recall"],
                "avg_fact_f1": agg_eval["fact_f1"],
                "avg_answer_correctness": agg_eval["answer_correctness"],
                "avg_faithfulness": agg_eval["faithfulness"],
                "error_count": error_count,
                "generation_error_count": gen_error_count,
                "successful_runs": successful_runs,
            }

        routing_summary: Optional[Dict[str, Any]] = None
        if routing_records:
            per_strat: Dict[str, Dict[str, Any]] = {}
            for rec in routing_records:
                exp = rec["expected_strategy"]
                entry = per_strat.setdefault(exp, {"total": 0, "correct": 0})
                entry["total"] += 1
                if rec["correct"]:
                    entry["correct"] += 1
            for entry in per_strat.values():
                entry["accuracy"] = round(entry["correct"] / entry["total"], 4) if entry["total"] else 0.0
            total_correct = sum(1 for rec in routing_records if rec["correct"])
            routing_summary = {
                "total_labeled": len(routing_records),
                "correct": total_correct,
                "accuracy": round(total_correct / len(routing_records), 4),
                "per_strategy": per_strat,
            }

        return {
            "timestamp": datetime.now().isoformat(),
            "total_test_cases": len(test_cases),
            "top_k": self.top_k,
            "summary": summary,
            "routing_summary": routing_summary,
            "results": benchmark_results,
        }

    @staticmethod
    def format_summary_dataframe(benchmark_output: Dict[str, Any]) -> pd.DataFrame:
        """Format benchmark summary into a readable comparison DataFrame."""
        summary = benchmark_output.get("summary", {})
        rows: List[Dict[str, Any]] = []

        pretty_names = {
            "vector": "1. Vector (Semantic FAISS)",
            "bm25": "2. BM25 (Keyword Lexical)",
            "pageindex": "3. PageIndex (Structure-Aware)",
            "hybrid": "4. Hybrid (Dense + Sparse RRF)",
        }

        has_answer_metrics = any(
            stats.get("avg_answer_correctness") is not None
            for stats in summary.values()
        )

        for strat, stats in summary.items():
            row: Dict[str, Any] = {
                "Retrieval Strategy": pretty_names.get(strat, strat.upper()),
                "Avg Latency (ms)": stats.get("avg_retrieval_time_ms", 0.0),
                "Avg Chunks": stats.get("avg_chunks_retrieved", 0.0),
                "Precision@K": stats.get("avg_precision_at_k", 0.0),
                "Recall@K": stats.get("avg_recall_at_k", 0.0),
                "Fact F1": stats.get("avg_fact_f1", 0.0),
                "GT Overlap": stats.get("avg_ground_truth_overlap", 0.0),
                "Errors": stats.get("error_count", 0),
                "Success": f"{stats.get('successful_runs', 0)}/{benchmark_output.get('total_test_cases', 0)}",
            }
            if has_answer_metrics:
                row["Answer F1"] = stats.get("avg_answer_correctness")
                row["Faithfulness"] = stats.get("avg_faithfulness")
            rows.append(row)

        import pandas as pd
        return pd.DataFrame(rows)

    @staticmethod
    def save_benchmark_report(benchmark_output: Dict[str, Any], output_dir: str = "data/benchmarks") -> str:
        """Save benchmark run output to a JSON file."""
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"benchmark_4way_{timestamp}.json"
        path = os.path.join(output_dir, filename)

        with open(path, "w", encoding="utf-8") as f:
            json.dump(benchmark_output, f, indent=2)

        return path
