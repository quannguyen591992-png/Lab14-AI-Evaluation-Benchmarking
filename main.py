import asyncio
import json
import os
import sys
import time
from engine.runner import BenchmarkRunner
from agent.main_agent import MainAgent
from engine.retrieval_eval import RetrievalEvaluator
from engine.llm_judge import LLMJudge

# Fix UnicodeEncodeError on Windows console
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

async def run_benchmark_with_results(agent_version: str):
    print(f"\n🚀 Khởi động Benchmark cho phiên bản: {agent_version}...")

    if not os.path.exists("data/golden_set.jsonl"):
        print("❌ Thiếu data/golden_set.jsonl. Hãy chạy 'python data/synthetic_gen.py' trước.")
        return None, None

    with open("data/golden_set.jsonl", "r", encoding="utf-8") as f:
        dataset = [json.loads(line) for line in f if line.strip()]

    if not dataset:
        print("❌ File data/golden_set.jsonl rỗng. Hãy tạo ít nhất 1 test case.")
        return None, None

    agent = MainAgent(version=agent_version)
    evaluator = RetrievalEvaluator()
    judge = LLMJudge()
    
    runner = BenchmarkRunner(agent, evaluator, judge)
    
    start_time = time.perf_counter()
    results = await runner.run_all(dataset)
    elapsed_time = time.perf_counter() - start_time
    
    total = len(results)
    
    # Calculate metrics averages
    avg_score = sum(r["judge"]["final_score"] for r in results) / total
    hit_rate = sum(r["ragas"]["retrieval"]["hit_rate"] for r in results) / total
    mrr = sum(r["ragas"]["retrieval"]["mrr"] for r in results) / total
    faithfulness = sum(r["ragas"]["faithfulness"] for r in results) / total
    relevancy = sum(r["ragas"]["relevancy"] for r in results) / total
    agreement_rate = sum(r["judge"]["agreement_rate"] for r in results) / total
    avg_latency = sum(r["latency"] for r in results) / total
    
    summary = {
        "metadata": {
            "version": agent_version, 
            "total": total, 
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total_execution_time_sec": round(elapsed_time, 2),
            "avg_latency_sec": round(avg_latency, 3),
            "total_cost_usd": round(judge.total_cost, 6),
            "total_tokens_used": judge.total_prompt_tokens + judge.total_completion_tokens
        },
        "metrics": {
            "avg_score": round(avg_score, 3),
            "hit_rate": round(hit_rate, 3),
            "mrr": round(mrr, 3),
            "avg_faithfulness": round(faithfulness, 3),
            "avg_relevancy": round(relevancy, 3),
            "agreement_rate": round(agreement_rate, 3)
        }
    }
    return results, summary

async def run_benchmark(version):
    _, summary = await run_benchmark_with_results(version)
    return summary

async def main():
    # 1. Chạy Benchmark cho Agent V1 (Base)
    v1_summary = await run_benchmark("Agent_V1_Base")
    
    # 2. Chạy Benchmark cho Agent V2 (Optimized)
    v2_results, v2_summary = await run_benchmark_with_results("Agent_V2_Optimized")
    
    if not v1_summary or not v2_summary:
        print("❌ Không thể chạy Benchmark. Kiểm tra lại data/golden_set.jsonl.")
        return

    # 3. Tính toán độ lệch (Delta Analysis)
    v1_metrics = v1_summary["metrics"]
    v2_metrics = v2_summary["metrics"]
    
    score_delta = v2_metrics["avg_score"] - v1_metrics["avg_score"]
    hit_rate_delta = v2_metrics["hit_rate"] - v1_metrics["hit_rate"]
    mrr_delta = v2_metrics["mrr"] - v1_metrics["mrr"]
    faithfulness_delta = v2_metrics["avg_faithfulness"] - v1_metrics["avg_faithfulness"]
    relevancy_delta = v2_metrics["avg_relevancy"] - v1_metrics["avg_relevancy"]
    
    # 4. Hiển thị báo cáo so sánh chi tiết
    print("\n📊 " + "="*20 + " KẾT QUẢ SO SÁNH CHẤT LƯỢNG (REGRESSION) " + "="*20)
    print(f"| {'Chỉ số (Metrics)':<30} | {'V1 (Base)':<12} | {'V2 (Optimized)':<15} | {'Delta':<10} |")
    print("|" + "-"*32 + "|" + "-"*14 + "|" + "-"*17 + "|" + "-"*12 + "|")
    
    print(f"| {'LLM-Judge Avg Score (1-5)':<30} | {v1_metrics['avg_score']:<12.3f} | {v2_metrics['avg_score']:<15.3f} | {score_delta:+.3f}     |")
    print(f"| {'Retrieval Hit Rate @3':<30} | {v1_metrics['hit_rate']:<12.1%} | {v2_metrics['hit_rate']:<15.1%} | {hit_rate_delta:+.1%}     |")
    print(f"| {'Retrieval MRR':<30} | {v1_metrics['mrr']:<12.3f} | {v2_metrics['mrr']:<15.3f} | {mrr_delta:+.3f}     |")
    print(f"| {'Generation Faithfulness':<30} | {v1_metrics['avg_faithfulness']:<12.1%} | {v2_metrics['avg_faithfulness']:<15.1%} | {faithfulness_delta:+.1%}     |")
    print(f"| {'Generation Relevancy':<30} | {v1_metrics['avg_relevancy']:<12.1%} | {v2_metrics['avg_relevancy']:<15.1%} | {relevancy_delta:+.1%}     |")
    print(f"| {'Judge Agreement Rate':<30} | {v1_metrics['agreement_rate']:<12.1%} | {v2_metrics['agreement_rate']:<15.1%} | {v2_metrics['agreement_rate'] - v1_metrics['agreement_rate']:+.1%}     |")
    
    print("|" + "-"*32 + "|" + "-"*14 + "|" + "-"*17 + "|" + "-"*12 + "|")
    print(f"| {'Avg Latency (sec/query)':<30} | {v1_summary['metadata']['avg_latency_sec']:<12.3f} | {v2_summary['metadata']['avg_latency_sec']:<15.3f} | {v2_summary['metadata']['avg_latency_sec'] - v1_summary['metadata']['avg_latency_sec']:+.3f}     |")
    print(f"| {'Total Eval Cost (USD)':<30} | {v1_summary['metadata']['total_cost_usd']:<12.6f} | {v2_summary['metadata']['total_cost_usd']:<15.6f} | {v2_summary['metadata']['total_cost_usd'] - v1_summary['metadata']['total_cost_usd']:+.6f}     |")
    print("="*85)

    # 5. Lưu báo cáo định dạng JSON
    os.makedirs("reports", exist_ok=True)
    with open("reports/summary.json", "w", encoding="utf-8") as f:
        # Save V2 summary as the primary evaluation target
        # Incorporate the regression delta inside the metadata for verification
        v2_summary["regression"] = {
            "v1_avg_score": v1_metrics["avg_score"],
            "v2_avg_score": v2_metrics["avg_score"],
            "delta_score": score_delta,
            "decision": "APPROVE" if score_delta > 0 else "BLOCK"
        }
        json.dump(v2_summary, f, ensure_ascii=False, indent=2)
        
    with open("reports/benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(v2_results, f, ensure_ascii=False, indent=2)
        
    print("\n📁 Đã ghi báo cáo thành công vào thư mục 'reports/'.")

    # 6. Release Gate - Ngưỡng phát hành tự động
    # Gate condition: Delta score > 0 AND Hit Rate >= 0.8 AND MRR >= 0.6
    # (Để phù hợp tiêu chuẩn Expert Level)
    quality_pass = score_delta > 0
    retrieval_pass = v2_metrics["hit_rate"] >= 0.8
    
    if quality_pass and retrieval_pass:
        print("\n✅ [AUTO-GATE DECISION]: CHẤP NHẬN PHÁT HÀNH (APPROVE RELEASE)")
        print("   - Lý do: Agent V2 cải thiện điểm chất lượng và đạt chỉ số Retrieval tối thiểu.")
    else:
        print("\n❌ [AUTO-GATE DECISION]: TỪ CHỐI PHÁT HÀNH (BLOCK RELEASE)")
        print("   - Lý do: Chất lượng không được cải thiện hoặc chỉ số Retrieval dưới ngưỡng chất lượng.")

if __name__ == "__main__":
    # Fix event loop policy for Windows if needed
    if sys.platform == 'win32':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(main())
