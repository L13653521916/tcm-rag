"""CLI entry for RAGAS evaluation."""

import json
import logging

from app.evaluation.ragas_runner import run_ragas_evaluation

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def run_evaluation(limit: int | None = None) -> dict:
    return run_ragas_evaluation(limit=limit)


if __name__ == "__main__":
    print(json.dumps(run_evaluation(), ensure_ascii=False, indent=2))
