import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)


def compute_pos_metrics(eval_prediction):
    """
    Compute the evaluation metrics for the POS tagger.

    Positions associated with the -100 label are ignored,
    as they correspond to special tokens or subtokens.

    Args:
        eval_prediction: Object containing the model predictions
            and the reference labels.

    Returns:
        dict: Accuracy, macro precision, macro recall,
            macro F1 and weighted F1.
    """
    predictions = eval_prediction.predictions
    labels = eval_prediction.label_ids

    if isinstance(predictions, tuple):
        predictions = predictions[0]

    predictions = np.argmax(predictions, axis=-1)

    true_predictions = []
    true_labels = []

    for prediction, label in zip(predictions, labels):
        for predicted_id, label_id in zip(prediction, label):
            if label_id != -100:
                true_predictions.append(predicted_id)
                true_labels.append(label_id)

    return {
        "accuracy": accuracy_score(
            true_labels,
            true_predictions,
        ),
        "precision_macro": precision_score(
            true_labels,
            true_predictions,
            average="macro",
            zero_division=0,
        ),
        "recall_macro": recall_score(
            true_labels,
            true_predictions,
            average="macro",
            zero_division=0,
        ),
        "f1_macro": f1_score(
            true_labels,
            true_predictions,
            average="macro",
            zero_division=0,
        ),
        "f1_weighted": f1_score(
            true_labels,
            true_predictions,
            average="weighted",
            zero_division=0,
        ),
    }
