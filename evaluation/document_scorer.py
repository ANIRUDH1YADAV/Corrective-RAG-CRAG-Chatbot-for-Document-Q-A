import re

from core.groq_client import get_groq_client
from core.config import EVALUATOR_MODEL
from utils.prompts import SCORE_DOC_PROMPT


def score_document_relevance(
    query: str,
    document_text: str
) -> float:
    """
    Calculate a whole-document relevance score from 0 to 10.
    """

    client = get_groq_client()

    prompt = SCORE_DOC_PROMPT.format(
        query=query,
        document=document_text
    )

    response = client.chat.completions.create(
        model=EVALUATOR_MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0,
        max_tokens=300
    )

    raw_content = (
        response.choices[0]
        .message
        .content
        .strip()
    )

    try:
        # Ideal case:
        # model returns something like "7" or "8.5"
        score = float(raw_content)

    except ValueError:
        # Fallback for outputs like:
        # "Score: 7"
        # "7/10"
        # "The score is 8.5"
        match = re.search(
            r"-?\d+(\.\d+)?",
            raw_content
        )

        if match:
            score = float(match.group())
        else:
            print(
                "Could not parse a score from model output: "
                f"{raw_content!r}"
            )
            return 0.0

    # Keep score inside the valid 0-10 range.
    return max(
        0.0,
        min(10.0, score)
    )