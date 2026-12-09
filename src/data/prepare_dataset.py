
import json
import random
import re
from collections import defaultdict

from src.config import RAW_DATA, PROCESSED


def clean_text(text):

    text = str(text or "").strip()

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    # Mask email addresses
    text = re.sub(
        r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
        "[EMAIL]",
        text,
        flags=re.I
    )

    # Mask phone numbers
    text = re.sub(
        r"\b(?:\+?\d[\d\s().-]{7,}\d)\b",
        "[PHONE]",
        text
    )

    return text


def main():

    if not RAW_DATA.exists():
        raise FileNotFoundError(RAW_DATA)

    rows = [
        json.loads(line)
        for line in RAW_DATA.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    cleaned = []
    seen = set()

    for row in rows:

        question = clean_text(
            row.get("question")
        )

        answer = clean_text(
            row.get("answer")
        )

        intent = clean_text(
            row.get("intent", "other")
        ).lower()

        key = (
            question.casefold(),
            answer.casefold()
        )

        if not question or not answer:
            continue

        if key in seen:
            continue

        seen.add(key)

        cleaned.append({
            "ticket_id": str(row.get("ticket_id", "")),
            "intent": intent,
            "question": question,
            "answer": answer,
            "priority": str(
                row.get("priority", "medium")
            ).lower()
        })

    # Split by intent
    groups = defaultdict(list)

    for row in cleaned:
        groups[row["intent"]].append(row)

    rng = random.Random(42)

    train = []
    validation = []
    test = []

    for group in groups.values():

        rng.shuffle(group)

        n = len(group)

        if n >= 5:
            n_test = max(1, round(n * 0.15))
            n_val = max(1, round(n * 0.15))

        elif n >= 3:
            n_test = 1
            n_val = 1

        else:
            n_test = 0
            n_val = 0

        test.extend(group[:n_test])

        validation.extend(
            group[n_test:n_test + n_val]
        )

        train.extend(
            group[n_test + n_val:]
        )

    PROCESSED.mkdir(
        parents=True,
        exist_ok=True
    )

    splits = {
        "train": train,
        "validation": validation,
        "test": test
    }

    for name, records in splits.items():

        path = PROCESSED / f"{name}.jsonl"

        with path.open(
            "w",
            encoding="utf-8"
        ) as file:

            for record in records:

                file.write(
                    json.dumps(
                        record,
                        ensure_ascii=False
                    ) + "\n"
                )

    print("Dataset preparation completed")

    print("Train:", len(train))
    print("Validation:", len(validation))
    print("Test:", len(test))

    if len(cleaned) < 100:
        print(
            "Warning: small dataset. "
            "Use more reviewed examples for real training."
        )


if __name__ == "__main__":
    main()
