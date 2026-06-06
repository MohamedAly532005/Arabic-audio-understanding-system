import jiwer
from rouge_score import rouge_scorer
import numpy as np

class ArabicEvaluator:
    def __init__(self):
        self.rouge_scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=False)

    def calculate_wer(self, reference: str, hypothesis: str) -> float:
        """Calculate Word Error Rate (WER)."""
        if not reference or not hypothesis:
            return 1.0 if reference != hypothesis else 0.0
        return jiwer.wer(reference, hypothesis)

    def calculate_rouge(self, reference: str, hypothesis: str) -> dict:
        """Calculate ROUGE scores."""
        if not reference or not hypothesis:
            return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
        
        scores = self.rouge_scorer.score(reference, hypothesis)
        return {
            "rouge1": round(scores['rouge1'].fmeasure, 4),
            "rouge2": round(scores['rouge2'].fmeasure, 4),
            "rougeL": round(scores['rougeL'].fmeasure, 4)
        }

    def calculate_precision_at_k(self, relevant_ids: list, retrieved_ids: list, k: int) -> float:
        """Calculate Precision@K for search."""
        if k <= 0:
            return 0.0
        
        retrieved_at_k = retrieved_ids[:k]
        relevant_retrieved = [idx for idx in retrieved_at_k if idx in relevant_ids]
        
        return round(len(relevant_retrieved) / k, 4)

    def calculate_recall_at_k(self, relevant_ids: list, retrieved_ids: list, k: int) -> float:
        """Calculate Recall@K for search."""
        if not relevant_ids:
            return 0.0
        
        retrieved_at_k = retrieved_ids[:k]
        relevant_retrieved = [idx for idx in retrieved_at_k if idx in relevant_ids]
        
        return round(len(relevant_retrieved) / len(relevant_ids), 4)

    def run_full_evaluation(self, asr_pairs: list, sum_pairs: list) -> dict:
        """
        Run evaluation on multiple pairs.
        asr_pairs: list of (reference, hypothesis)
        sum_pairs: list of (reference, hypothesis)
        """
        results = {
            "asr_avg_wer": 0.0,
            "summarization_avg_rouge": {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
        }

        if asr_pairs:
            wers = [self.calculate_wer(r, h) for r, h in asr_pairs]
            results["asr_avg_wer"] = round(float(np.mean(wers)), 4)

        if sum_pairs:
            rouge1_list, rouge2_list, rougeL_list = [], [], []
            for r, h in sum_pairs:
                scores = self.calculate_rouge(r, h)
                rouge1_list.append(scores["rouge1"])
                rouge2_list.append(scores["rouge2"])
                rougeL_list.append(scores["rougeL"])
            
            results["summarization_avg_rouge"] = {
                "rouge1": round(float(np.mean(rouge1_list)), 4),
                "rouge2": round(float(np.mean(rouge2_list)), 4),
                "rougeL": round(float(np.mean(rougeL_list)), 4)
            }

        return results
