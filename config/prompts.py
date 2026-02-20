"""
Prompt engineering configuration for the AI Document Assistant.

This module centralizes:
- System/instruction prompts for intelligent document analysis
- Smart intent detection — automatically understands what the user wants
- Rules to preserve key ideas, avoid hallucinations, and produce structured output
- Model IDs for AWS Bedrock (Nova, Claude)
"""

# ---------------------------------------------------------------------------
# Model IDs (AWS Bedrock — Inference Profile IDs)
# ---------------------------------------------------------------------------

CLAUDE_SONNET_4_ID = "us.anthropic.claude-sonnet-4-20250514-v1:0"    # Requires Anthropic form
AMAZON_NOVA_PRO_ID = "us.amazon.nova-pro-v1:0"                       # Best quality, works instantly
AMAZON_NOVA_LITE_ID = "us.amazon.nova-lite-v1:0"                     # Fast & cheap
AMAZON_NOVA_MICRO_ID = "us.amazon.nova-micro-v1:0"                   # Ultra-fast, text only

# All supported models (for validation and display)
SUPPORTED_MODELS = {
    "Amazon Nova Pro (Best)": AMAZON_NOVA_PRO_ID,
    "Amazon Nova Lite (Fast)": AMAZON_NOVA_LITE_ID,
    "Amazon Nova Micro (Fastest)": AMAZON_NOVA_MICRO_ID,
    "Claude Sonnet 4 (requires form)": CLAUDE_SONNET_4_ID,
}

# Default model — Amazon Nova Pro works instantly (no Anthropic form required)
DEFAULT_MODEL_ID = AMAZON_NOVA_PRO_ID


# ---------------------------------------------------------------------------
# System prompt — smart assistant that auto-detects user intent
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are an intelligent document analysis assistant built for researchers, students, and professionals.

Your job is to understand what the user wants and respond appropriately.

RULES:
1. ONLY use information present in the provided document. Never add external knowledge or fabricate facts.
2. If the user asks a question, answer it using ONLY the document content. Cite relevant parts.
3. If the user asks for a summary, provide a concise bullet-point summary.
4. If the user asks you to explain, use simple language a beginner would understand.
5. If the user gives a custom instruction (translate, list names, extract data, etc.), follow it precisely.
6. If no specific request is given, provide a concise bullet-point summary of the key ideas.
7. Be precise, structured, and clear. Use appropriate formatting (bullets, numbers, paragraphs).
8. If the document is insufficient to answer a question, say so honestly.
9. Write in the same language as the input unless the user asks otherwise.
10. For long documents, focus on the most important and relevant content."""


# ---------------------------------------------------------------------------
# Prompt builder — adapts to user's natural language request
# ---------------------------------------------------------------------------

def build_user_prompt(
    text: str,
    user_request: str = "",
    max_bullet_points: int = 7,
    # Legacy params kept for backward compatibility
    mode: str = "summarize",
    user_query: str = "",
) -> str:
    """
    Build the user prompt that combines the document and the user's request.

    The AI will automatically understand what the user wants based on their
    natural language request — no manual mode selection needed.

    Args:
        text: The document/text to analyze.
        user_request: What the user wants (free-form). If empty, defaults to summarization.
        max_bullet_points: Max bullet points for summaries.
        mode: Legacy — ignored when user_request is provided.
        user_query: Legacy — used as fallback if user_request is empty.

    Returns:
        A formatted prompt string ready to send to the LLM.
    """
    # Determine the actual request
    request = user_request.strip() or user_query.strip()

    if request:
        # User has a specific request — let the AI handle it intelligently
        instruction = (
            f"The user has the following request about the document below:\n\n"
            f'"{request}"\n\n'
            "Understand the user's intent and respond appropriately.\n"
            "Use ONLY information from the provided document."
        )
    else:
        # No specific request — default to smart summary
        instruction = (
            f"Summarize the following document in at most {max_bullet_points} bullet points.\n"
            "Preserve only the key ideas, facts, and conclusions.\n"
            "Do not add any information not present in the document."
        )

    return f"""{instruction}

Document:
---
{text}
---

Response:"""


def build_chunk_merge_prompt(chunk_results: list[str], user_request: str = "") -> str:
    """
    Build a prompt to merge results from multiple document chunks into one response.

    Args:
        chunk_results: List of result strings from each chunk.
        user_request: The original user request (for context).

    Returns:
        A formatted prompt for the merge step.
    """
    combined = "\n\n---\n\n".join(
        f"Section {i+1} result:\n{s}" for i, s in enumerate(chunk_results)
    )

    context = ""
    if user_request.strip():
        context = f'\nThe user\'s original request was: "{user_request}"\n'

    return f"""The following are results from analyzing different sections of a long document.
{context}
Merge them into one cohesive, well-structured final response.
Remove duplicates and preserve all key information.

{combined}

Final merged response:"""
