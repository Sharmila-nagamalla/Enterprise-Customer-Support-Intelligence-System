
import argparse
import json

from src.rag.pipeline import CustomerSupportRAG


def main():

    parser = argparse.ArgumentParser(
        description="Enterprise Customer Support Intelligence System"
    )

    parser.add_argument(
        "--question",
        required=True,
        help="Customer support question"
    )

    parser.add_argument(
        "--few-shot",
        action="store_true",
        help="Use few-shot prompt engineering"
    )

    args = parser.parse_args()

    app = CustomerSupportRAG()

    result = app.ask(
        args.question,
        few_shot=args.few_shot
    )

    print(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False
        )
    )


if __name__ == "__main__":
    main()
