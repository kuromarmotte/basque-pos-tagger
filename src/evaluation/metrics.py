import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)


def compute_pos_metrics(eval_prediction):
    """
    Calcule les métriques d'évaluation du POS tagger.

    Les positions associées au label -100 sont ignorées,
    car elles correspondent aux tokens spéciaux ou aux sous-tokens.

    Args:
        eval_prediction: Objet contenant les prédictions du modèle
            et les labels de référence.

    Returns:
        dict: Accuracy, précision macro, rappel macro,
            F1 macro et F1 pondéré.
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
