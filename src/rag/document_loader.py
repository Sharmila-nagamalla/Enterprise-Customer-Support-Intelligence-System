
from pathlib import Path


def load_markdown_documents(directory):

    """
    Load all Markdown policy documents from a directory.

    Returns:
        List of dictionaries containing document text and source.
    """

    directory = Path(directory)

    documents = []

    if not directory.exists():

        raise FileNotFoundError(
            f"Knowledge base directory not found: {directory}"
        )

    markdown_files = sorted(
        directory.glob("*.md")
    )

    if not markdown_files:

        raise FileNotFoundError(
            f"No Markdown files found in: {directory}"
        )

    for file_path in markdown_files:

        try:

            text = file_path.read_text(
                encoding="utf-8"
            ).strip()

            if not text:
                print(f"Skipping empty file: {file_path.name}")
                continue

            documents.append({

                "text": text,

                "source": file_path.name

            })

            print(
                f"Loaded: {file_path.name}"
            )

        except OSError as error:

            print(
                f"Could not read {file_path.name}: {error}"
            )

    print(
        f"\nSuccessfully loaded {len(documents)} Markdown documents."
    )

    return documents
