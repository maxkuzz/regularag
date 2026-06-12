import json
from pathlib import Path
import sys
import yaml
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.ingestion.cleaning import clean_extracted_text
from src.ingestion.loaders import load_html, load_md, load_pdf


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCES_PATH = PROJECT_ROOT / "data" / "sources.yaml"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "documents.jsonl"


def load_text_by_type(source_type: str, local_path: Path) -> str:
    if source_type == "html":
        return load_html(local_path)

    if source_type == "md":
        return load_md(local_path)

    if source_type == "pdf":
        return load_pdf(local_path)

    raise ValueError(f"Unsupported source_type: {source_type}")


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with SOURCES_PATH.open("r", encoding="utf-8") as f:
        sources = yaml.safe_load(f)

    if not isinstance(sources, list):
        raise ValueError("data/sources.yaml must contain a list of sources")

    documents = []

    for source in tqdm(sources, desc="Building documents"):
        doc_id = source["doc_id"]
        source_type = source["source_type"]
        local_path = PROJECT_ROOT / source["local_path"]

        if not local_path.exists():
            raise FileNotFoundError(
                f"File not found for doc_id={doc_id}: {local_path}"
            )

        text = load_text_by_type(source_type, local_path)
        text = clean_extracted_text(text)

        if not text.strip():
            raise ValueError(
                f"Empty extracted text for doc_id={doc_id}: {local_path}"
            )

        document = {
            "doc_id": doc_id,
            "title": source["title"],
            "source_type": source_type,
            "source_url": source.get("source_url"),
            "local_path": source["local_path"],
            "trusted": source.get("trusted", False),
            "status": source.get("status"),
            "classification": source.get("classification", "public"),
            "allowed_roles": source.get("allowed_roles", []),
            "text": text,
            "char_count": len(text),
        }

        documents.append(document)

    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        for document in documents:
            f.write(json.dumps(document, ensure_ascii=False) + "\n")

    print(f"Saved {len(documents)} documents to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
