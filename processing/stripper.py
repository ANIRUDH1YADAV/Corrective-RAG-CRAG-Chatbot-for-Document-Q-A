import nltk

# Ensure NLTK sentence-tokenizer resources are available.
for resource in ("punkt", "punkt_tab"):
    try:
        nltk.data.find(f"tokenizers/{resource}")
    except LookupError:
        nltk.download(resource, quiet=True)

def split_sentences(text: str) -> list:
    """Split text into sentence strips."""
    return nltk.sent_tokenize(text)