from torch.utils.data import Dataset
from transformers import DataCollatorForTokenClassification, Trainer, TrainingArguments

from src.evaluation.metrics import compute_pos_metrics


class POSDataset(Dataset):
    """
    Represents a dataset intended for token classification.

    Each example contains token IDs, the attention mask
    and the corresponding UPOS labels.

    Args:
        tokenized_data (dict): Dictionary containing the tokenized
            sequences, attention masks and aligned labels.

    Returns:
        An example containing input_ids, attention_mask and labels
        for a given sentence.
    """

    def __init__(self, tokenized_data):
        self.input_ids = tokenized_data["input_ids"]
        self.attention_mask = tokenized_data["attention_mask"]
        self.labels = tokenized_data["labels"]

    def __len__(self):
        """Returns the number of sentences in the dataset."""
        return len(self.input_ids)

    def __getitem__(self, index):
        """Returns the tokenized data for a sentence."""
        return {
            "input_ids": self.input_ids[index],
            "attention_mask": self.attention_mask[index],
            "labels": self.labels[index],
        }


def create_data_collator(tokenizer):
    """
    The collator dynamically adds padding to input sequences
    and their labels so that all sequences in the same batch
    have the same length.

    Args:
        tokenizer: Hugging Face tokenizer used to pad
            the sequences.

    Returns:
        DataCollatorForTokenClassification: A collator that prepares
        batches of tokenized sequences for model training.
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
    Configures the Hugging Face Trainer for POS tagger fine-tuning.

    Args:
        model: Token classification model to be trained.
        train_dataset: Dataset used for training.
        dev_dataset: Dataset used for validation.
        tokenizer: Tokenizer associated with the model.
        output_dir (str): Directory where results are saved.

    Returns:
        Trainer: Object configured to train and evaluate the model.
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
