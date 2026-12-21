from fastapi import APIRouter, HTTPException, Query

router = APIRouter(prefix="/api/eval", tags=["eval"])


@router.post("/ragas")
def run_ragas_eval(limit: int = Query(default=-1, description="评估条数，-1 表示使用 .env 中 EVAL_SAMPLE_LIMIT")):
    try:
        from app.evaluation.ragas_runner import run_ragas_evaluation

        effective_limit = None if limit == -1 else limit
        report = run_ragas_evaluation(limit=effective_limit)
        return report
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"RAGAS 评估失败: {e}") from e


@router.get("/report")
def get_last_report():
    from app.config import EVAL_DIR
    import json

    path = EVAL_DIR / "last_report.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="尚无评估报告，请先运行评估")
    return json.loads(path.read_text(encoding="utf-8"))


@router.get("/dataset")
def get_eval_dataset():
    from app.config import EVAL_DIR
    import json

    path = EVAL_DIR / "test_set.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="测试集不存在")
    return json.loads(path.read_text(encoding="utf-8"))
