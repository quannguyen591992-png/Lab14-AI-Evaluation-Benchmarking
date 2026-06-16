import asyncio
import time
from typing import List, Dict, Any

class BenchmarkRunner:
    """
    Asynchronous Benchmark Runner.
    Runs evaluations concurrently using asyncio.Semaphore to prevent LLM API rate limits.
    """
    def __init__(self, agent, evaluator, judge):
        self.agent = agent
        self.evaluator = evaluator
        self.judge = judge

    async def run_single_test(self, test_case: Dict[str, Any]) -> Dict[str, Any]:
        start_time = time.perf_counter()
        
        # 1. Query Agent
        response = await self.agent.query(test_case["question"])
        latency = time.perf_counter() - start_time
        
        # 2. Run Evaluator (Hit Rate, MRR, Faithfulness, Relevancy)
        ragas_scores = await self.evaluator.score(test_case, response)
        
        # 3. Run Multi-Judge Consensus
        judge_result = await self.judge.evaluate_multi_judge(
            test_case["question"], 
            response["answer"], 
            test_case["expected_answer"]
        )
        
        return {
            "test_case": test_case["question"],
            "agent_response": response["answer"],
            "expected_answer": test_case["expected_answer"],
            "latency": latency,
            "ragas": ragas_scores,
            "judge": judge_result,
            "status": "fail" if judge_result["final_score"] < 3.0 else "pass"
        }

    async def run_all(self, dataset: List[Dict[str, Any]], max_concurrency: int = 15) -> List[Dict[str, Any]]:
        """
        Runs all test cases concurrently with a concurrency limit.
        """
        sem = asyncio.Semaphore(max_concurrency)
        
        async def worker(case):
            async with sem:
                return await self.run_single_test(case)
                
        tasks = [worker(case) for case in dataset]
        results = await asyncio.gather(*tasks)
        return results
