"""Dataset loader and validator for ContractRisk AI Evaluation Framework"""
import json
from pathlib import Path
from typing import List, Optional
from evaluation.schemas import EvaluationCase


DATASET_PATH = Path(__file__).parent / "dataset.json"


def load_evaluation_dataset(dataset_path: Optional[Path] = None) -> List[EvaluationCase]:
    """
    Load and validate the evaluation dataset from disk.

    Args:
        dataset_path: Optional custom path to dataset JSON. Defaults to evaluation/dataset.json.

    Returns:
        List of validated EvaluationCase Pydantic models.
    """
    path = dataset_path or DATASET_PATH
    if not path.exists():
        raise FileNotFoundError(f"Evaluation dataset file not found at: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError(f"Dataset root must be a list of cases, got {type(data)}")

    cases = [EvaluationCase.model_validate(item) for item in data]
    return cases


def get_cases_by_category(category: str, dataset_path: Optional[Path] = None) -> List[EvaluationCase]:
    """Retrieve evaluation cases filtered by primary category focus"""
    all_cases = load_evaluation_dataset(dataset_path)
    return [c for c in all_cases if c.category_focus.lower() == category.lower()]


def get_difficult_cases(dataset_path: Optional[Path] = None) -> List[EvaluationCase]:
    """Retrieve evaluation cases tagged as difficult or edge_case"""
    all_cases = load_evaluation_dataset(dataset_path)
    return [c for c in all_cases if c.difficulty in ("difficult", "edge_case", "ocr_noisy")]
