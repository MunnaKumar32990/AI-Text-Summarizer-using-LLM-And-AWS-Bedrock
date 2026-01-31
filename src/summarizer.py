"""
Text Summarization using AWS Bedrock (Claude / Amazon Titan).

This module:
- Sends input text to AWS Bedrock via boto3
- Uses a configurable LLM (Claude or Amazon Titan)
- Returns and optionally displays the summarized output

Usage:
    python summarizer.py --text "Your long text here"
    python summarizer.py --file path/to/input.txt
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import boto3

# Add project root so we can import config
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.prompts import (
    AMAZON_TITAN_TEXT_ID,
    DEFAULT_MODEL_ID,
    SYSTEM_PROMPT,
    build_user_prompt,
)


# ---------------------------------------------------------------------------
# Bedrock client and invocation
# ---------------------------------------------------------------------------

def get_bedrock_client(region_name: Optional[str] = None):
    """
    Create and return a Bedrock Runtime client.

    Uses default credential chain: env vars (AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY),
    then shared credentials file, then IAM role.

    Args:
        region_name: AWS region (e.g. 'us-east-1'). If None, uses env AWS_REGION or default.

    Returns:
        boto3 client for 'bedrock-runtime'.
    """
    return boto3.client("bedrock-runtime", region_name=region_name)


def _invoke_claude(client, model_id: str, system_prompt: str, user_prompt: str, max_tokens: int, temperature: float):
    """
    Invoke a Claude model on Bedrock (Anthropic format).

    Request body format: anthropic_version, max_tokens, system, messages, temperature.
    """
    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": max_tokens,
        "temperature": temperature,
        "system": system_prompt,
        "messages": [
            {"role": "user", "content": user_prompt}
        ],
    }
    response = client.invoke_model(
        modelId=model_id,
        contentType="application/json",
        accept="application/json",
        body=json.dumps(body),
    )
    result = json.loads(response["body"].read())
    # Claude response: result["content"] is a list; we take the "text" from the last block.
    text = ""
    for block in result.get("content", []):
        if block.get("type") == "text":
            text += block.get("text", "")
    return text.strip()


def _invoke_titan(client, model_id: str, system_prompt: str, user_prompt: str, max_tokens: int, temperature: float):
    """
    Invoke Amazon Titan Text on Bedrock.

    Titan uses inputText; we combine system instruction and user prompt into one input.
    """
    # Titan does not have a separate system prompt; prepend instruction to the input
    input_text = f"{system_prompt}\n\n{user_prompt}"
    body = {
        "inputText": input_text,
        "textGenerationConfig": {
            "maxTokenCount": max_tokens,
            "temperature": temperature,
            "stopSequences": [],
        },
    }
    response = client.invoke_model(
        modelId=model_id,
        contentType="application/json",
        accept="application/json",
        body=json.dumps(body),
    )
    result = json.loads(response["body"].read())
    # Titan response: result["results"][0]["outputText"]
    output = result.get("results", [{}])[0].get("outputText", "")
    return output.strip()


def invoke_bedrock(
    text: str,
    model_id: Optional[str] = None,
    region_name: Optional[str] = None,
    max_tokens: int = 1024,
    temperature: float = 0.3,
    max_bullet_points: int = 7,
) -> str:
    """
    Send input text to AWS Bedrock and return the summarized output.

    Args:
        text: Raw text to summarize.
        model_id: Bedrock model ID (e.g. Claude or Titan). If None, uses DEFAULT_MODEL_ID.
        region_name: AWS region. If None, uses default from env or boto3.
        max_tokens: Maximum tokens in the model response.
        temperature: Lower = more deterministic; 0.2–0.4 is good for summarization.
        max_bullet_points: Hint for prompt (max bullet points in summary).

    Returns:
        The summarized text string.

    Raises:
        Exception: On Bedrock API or credential errors.
    """
    model_id = model_id or DEFAULT_MODEL_ID
    client = get_bedrock_client(region_name=region_name)
    system_prompt = SYSTEM_PROMPT
    user_prompt = build_user_prompt(text, max_bullet_points=max_bullet_points)

    if model_id.startswith("anthropic."):
        return _invoke_claude(client, model_id, system_prompt, user_prompt, max_tokens, temperature)
    if model_id.startswith("amazon.titan-"):
        return _invoke_titan(client, model_id, system_prompt, user_prompt, max_tokens, temperature)

    # Default to Claude-style invocation for unknown Anthropic models
    return _invoke_claude(client, model_id, system_prompt, user_prompt, max_tokens, temperature)


# ---------------------------------------------------------------------------
# CLI and main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Summarize text using AWS Bedrock (Claude or Amazon Titan)."
    )
    parser.add_argument(
        "--text",
        type=str,
        help="Raw text to summarize (use this or --file).",
    )
    parser.add_argument(
        "--file",
        type=Path,
        help="Path to a file containing text to summarize.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Bedrock model ID (e.g. anthropic.claude-3-sonnet-..., amazon.titan-text-express-v1). Default: Claude 3 Sonnet.",
    )
    parser.add_argument(
        "--region",
        type=str,
        default=None,
        help="AWS region (e.g. us-east-1). Default: from env or boto3.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=1024,
        help="Maximum tokens in the summary (default: 1024).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.3,
        help="Model temperature 0–1 (default: 0.3 for more deterministic output).",
    )
    parser.add_argument(
        "--max-bullet-points",
        type=int,
        default=7,
        help="Suggested max bullet points in summary (default: 7).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional file path to write the summary.",
    )
    args = parser.parse_args()

    # Resolve input text
    if args.text:
        input_text = args.text
    elif args.file:
        if not args.file.is_file():
            print(f"Error: File not found: {args.file}", file=sys.stderr)
            sys.exit(1)
        input_text = args.file.read_text(encoding="utf-8", errors="replace")
    else:
        print("Error: Provide either --text or --file.", file=sys.stderr)
        parser.print_help(sys.stderr)
        sys.exit(1)

    if not input_text.strip():
        print("Error: Input text is empty.", file=sys.stderr)
        sys.exit(1)

    print("Sending request to AWS Bedrock...", file=sys.stderr)
    try:
        summary = invoke_bedrock(
            text=input_text,
            model_id=args.model,
            region_name=args.region,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            max_bullet_points=args.max_bullet_points,
        )
    except Exception as e:
        print(f"Error calling Bedrock: {e}", file=sys.stderr)
        sys.exit(1)

    print("\n--- Summary ---\n")
    print(summary)

    if args.output:
        args.output.write_text(summary, encoding="utf-8")
        print(f"\nSummary written to: {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
