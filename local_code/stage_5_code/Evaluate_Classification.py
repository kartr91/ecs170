"""reuse the stage3 accuracy, macro/weighted metrics, and confusion matrix"""

# the shared evaluator reads true_y/pred_y and returns accuracy, macro/weighted
# precision/recall/f1, and a confusion matrix, reuse it instead of duplicating it
from local_code.stage_3_code.Evaluate_Classification import Evaluate_Classification

__all__ = ['Evaluate_Classification']
