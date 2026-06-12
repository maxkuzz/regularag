import re


def remove_toc_like_lines(text: str) -> str:
    """
    Removes common table-of-contents lines such as:
    3.2.1 General consideration regarding anonymisation ............. 14
    Annex III - Something ........................................... 39
    """
    cleaned_lines = []

    for line in text.splitlines():
        stripped = line.strip()

        if not stripped:
            cleaned_lines.append(line)
            continue

        # Lines with many dots followed by a page number
        if re.search(r"\.{5,}\s*\d+\s*$", stripped):
            continue

        # Lines that are mostly dots / separators
        if len(stripped) > 10 and stripped.count(".") / len(stripped) > 0.4:
            continue

        cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


def remove_repeated_empty_lines(text: str) -> str:
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def normalize_spaces(text: str) -> str:
    # Fix excessive spaces inside lines, but keep newlines
    lines = []
    for line in text.splitlines():
        line = re.sub(r"[ \t]+", " ", line).strip()
        lines.append(line)
    return "\n".join(lines)


def clean_extracted_text(text: str) -> str:
    text = normalize_spaces(text)
    text = remove_toc_like_lines(text)
    text = remove_repeated_empty_lines(text)
    return text