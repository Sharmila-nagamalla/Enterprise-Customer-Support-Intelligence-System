
from datasets import load_dataset

from src.config import PROCESSED


def format_instruction(example):

    text = f"""
### Instruction:

You are an enterprise customer-support assistant.

Be professional and helpful.

Follow the company policy.

Never claim an action happened without verified evidence.

### Customer Question:

{example['question']}

### Expected Response:

{example['answer']}
"""

    return {
        "text": text.strip()
    }


def load_training_data():

    train_path = PROCESSED / "train.jsonl"

    validation_path = (
        PROCESSED / "validation.jsonl"
    )

    if not train_path.exists():
        raise FileNotFoundError(
            "Run dataset preparation first."
        )

    if not validation_path.exists():
        raise FileNotFoundError(
            "Validation dataset not found."
        )

    train = load_dataset(
        "json",
        data_files=str(train_path),
        split="train"
    )

    validation = load_dataset(
        "json",
        data_files=str(validation_path),
        split="train"
    )

    train = train.map(
        format_instruction
    )

    validation = validation.map(
        format_instruction
    )

    return train, validation
