from torch.utils.data import Dataset
from transformers import DataCollatorForTokenClassification, Trainer, TrainingArguments

from src.evaluation.metrics import compute_pos_metrics


class POSDataset(Dataset):
    """
    Représente un jeu de données destiné à la classification de tokens.

    Chaque exemple contient les identifiants des tokens, le masque
    d'attention et les labels UPOS correspondants.

    Args:
        tokenized_data (dict): Dictionnaire contenant les séquences
            tokenisées, les masques d'attention et les labels alignés.

    Returns:
        Un exemple contenant input_ids, attention_mask et labels
        pour une phrase donnée.
    """

    def __init__(self, tokenized_data):
        self.input_ids = tokenized_data["input_ids"]
        self.attention_mask = tokenized_data["attention_mask"]
        self.labels = tokenized_data["labels"]

    def __len__(self):
        """Renvoie le nombre de phrases dans le jeu de données."""
        return len(self.input_ids)

    def __getitem__(self, index):
        """Renvoie les données tokenisées d'une phrase."""
        return {
            "input_ids": self.input_ids[index],
            "attention_mask": self.attention_mask[index],
            "labels": self.labels[index],
        }


def create_data_collator(tokenizer):
    """
    Le collateur ajoute dynamiquement du padding aux séquences
    d'entrée et à leurs labels afin que toutes les séquences
    d'un même batch aient la même longueur.

    Args:
        tokenizer: Tokenizer Hugging Face utilisé pour compléter
            les séquences.

    Returns:
        DataCollatorForTokenClassification: Un collateur qui prépare
        les batches de séquences tokenisées pour l'entraînement
        du modèle.
    """

    return DataCollatorForTokenClassification(
        tokenizer=tokenizer,
        padding=True,
    )


def create_trainer(
    model,
    train_dataset,
    dev_dataset,
    tokenizer,
    output_dir="outputs/pos-tagger",
):
    """
    Configure le Trainer Hugging Face pour le fine-tuning du POS tagger.

    Args:
        model: Modèle de classification de tokens à entraîner.
        train_dataset: Jeu de données utilisé pour l'entraînement.
        dev_dataset: Jeu de données utilisé pour la validation.
        tokenizer: Tokenizer associé au modèle.
        output_dir (str): Répertoire de sauvegarde des résultats.

    Returns:
        Trainer: Objet configuré pour entraîner et évaluer le modèle.
    """

    training_args = TrainingArguments(
        output_dir=output_dir,
        learning_rate=2e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=5,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        logging_strategy="epoch",
        report_to="none",
    )

    data_collator = create_data_collator(tokenizer)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=dev_dataset,
        data_collator=data_collator,
        compute_metrics=compute_pos_metrics,
    )

    return trainer
