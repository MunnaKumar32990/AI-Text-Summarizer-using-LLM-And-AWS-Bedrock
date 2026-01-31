"""
Prompt engineering configuration for text summarization.

This module centralizes:
- System/instruction prompts that define the summarization task
- Rules to preserve key ideas, avoid hallucinations, and produce structured output
- Model IDs for Claude and Amazon Titan (Bedrock)
"""

# ---------------------------------------------------------------------------
# Model IDs (AWS Bedrock)
# ---------------------------------------------------------------------------
# Use these when creating the Bedrock client and invoking the model.
# Enable the desired model in Bedrock console: Model access.

CLAUDE_3_SONNET_ID = "anthropic.claude-3-sonnet-20240229-v1:0"
CLAUDE_3_HAIKU_ID = "anthropic.claude-3-haiku-20240307-v1:0"
AMAZON_TITAN_TEXT_ID = "amazon.titan-text-express-v1"

# Default model used by the summarizer if not specified
DEFAULT_MODEL_ID = CLAUDE_3_SONNET_ID


# ---------------------------------------------------------------------------
# Summarization prompt strategy
# ---------------------------------------------------------------------------
# Goals:
# 1. Preserve key ideas from the source text
# 2. Avoid hallucinations (do not add information not in the source)
# 3. Produce concise, structured output (e.g., bullet points)

SYSTEM_PROMPT = """You are a precise summarization assistant. Your task is to summarize the given text.

Rules:
- Preserve all key ideas, facts, and conclusions from the source.
- Do not add any information that is not present in the source text.
- Output a concise, structured summary. Use bullet points for clarity.
- Keep the summary short: typically 3-7 bullet points or 1-2 short paragraphs.
- Write in the same language as the input text unless asked otherwise."""


def build_user_prompt(text: str, max_bullet_points: int = 7) -> str:
    """
    Build the user (human) prompt that will be sent to the LLM along with the input text.

    Args:
        text: The raw text to be summarized.
        max_bullet_points: Suggested maximum number of bullet points (hint for the model).

    Returns:
        A single string containing the instruction and the input text.
    """
    return f"""Summarize the following text in at most {max_bullet_points} bullet points. Preserve key ideas only. Do not add information that is not in the text.

Text to summarize:
---
{text}
---

Summary:"""
