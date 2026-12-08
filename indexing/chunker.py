from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list:
    """
    Split text into overlapping chunks of up to `chunk_size` characters using
    recursive character splitting.
    Tries paragraph breaks first, then sentence ends, then line breaks, then
    words, so chunks follow the document's structure where possible.
    """
    if not text:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        # Sentence ends come before single newlines: PDF extraction puts a
        # "\n" at the end of every visual line, which is often mid-sentence.
        separators=["\n\n", ". ", "\n", " ", ""],
        # Keep the period with the sentence it ends, not the next chunk.
        keep_separator="end",
        length_function=len,
    )
    return [chunk.strip() for chunk in splitter.split_text(text) if chunk.strip()]
