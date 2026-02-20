"""
AI Document Assistant — AWS Bedrock LLM Integration.

This module:
- Sends input text to AWS Bedrock via the unified Converse API
- Supports multiple analysis modes: summarize, key_findings, explain, ask, custom
- Automatically chunks large documents and merges results
- Works with Amazon Nova Pro/Lite, Claude Sonnet 4, and other Bedrock models

Usage:
    python summarizer.py --file document.txt
    python summarizer.py --file paper.txt --mode key_findings
    python summarizer.py --file paper.txt --mode ask --query "What methodology was used?"
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Optional

import boto3
from botocore.exceptions import (
    ClientError,
    NoCredentialsError,
    EndpointConnectionError,
)
from dotenv import load_dotenv

# Add project root so we can import config
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Load environment variables from .env file (credentials, region, etc.)
# This never overrides variables already set in the shell environment.
load_dotenv(PROJECT_ROOT / ".env", override=False)

from config.prompts import (
    DEFAULT_MODEL_ID,
    SUPPORTED_MODELS,
    SYSTEM_PROMPT,
    build_user_prompt,
    build_chunk_merge_prompt,
)

# Short aliases for CLI model shortcuts
MODEL_SHORTCUTS = {
    "nova-pro": "Amazon Nova Pro (Best)",
    "nova-lite": "Amazon Nova Lite (Fast)",
    "nova-micro": "Amazon Nova Micro (Fastest)",
    "claude-sonnet-4": "Claude Sonnet 4 (requires form)",
}


# ---------------------------------------------------------------------------
# Bedrock client and invocation
# ---------------------------------------------------------------------------

def get_bedrock_client(region_name: Optional[str] = None):
    """
    Create and return a Bedrock Runtime client.

    Uses default credential chain: env vars (AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY),
    then shared credentials file (~/.aws/credentials), then IAM role.

    Args:
        region_name: AWS region (e.g. 'us-east-1'). If None, uses env AWS_REGION or default.

    Returns:
        boto3 client for 'bedrock-runtime'.

    Raises:
        SystemExit: If AWS credentials are not configured.
    """
    region = region_name or os.environ.get("AWS_REGION", "us-east-1")
    try:
        client = boto3.client("bedrock-runtime", region_name=region)
        # Verify credentials are available (lazy check)
        client.meta.region_name  # noqa: B018 – ensures session is initialized
        return client
    except NoCredentialsError:
        print(
            "\n[ERROR] AWS credentials not found.\n"
            "Fix: Run 'aws configure' or set AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY environment variables.\n"
            "See docs/IAM_SETUP.md for details.",
            file=sys.stderr,
        )
        sys.exit(1)


def _invoke_model(client, model_id: str, system_prompt: str, user_prompt: str, max_tokens: int, temperature: float):
    """
    Invoke any Bedrock model using the unified Converse API.

    The Converse API provides a consistent interface across all Bedrock models
    (Claude, Amazon Nova, Mistral, etc.) without needing model-specific code.

    Args:
        client: Bedrock Runtime boto3 client.
        model_id: Bedrock model or inference profile ID.
        system_prompt: System/instruction prompt defining the task.
        user_prompt: User message containing the text to summarize.
        max_tokens: Maximum tokens in the response.
        temperature: Sampling temperature (0–1).

    Returns:
        The generated summary text.
    """
    response = client.converse(
        modelId=model_id,
        system=[{"text": system_prompt}],
        messages=[
            {
                "role": "user",
                "content": [{"text": user_prompt}],
            }
        ],
        inferenceConfig={
            "maxTokens": max_tokens,
            "temperature": temperature,
        },
    )
    # Converse API returns a unified response format
    output = response["output"]["message"]["content"][0]["text"]
    return output.strip()


# ---------------------------------------------------------------------------
# Document chunking for large texts
# ---------------------------------------------------------------------------

MAX_CHUNK_CHARS = 12_000   # ~3,000 tokens per chunk
CHUNK_OVERLAP_CHARS = 500  # overlap to avoid cutting mid-idea


def _split_into_chunks(text: str) -> list[str]:
    """
    Split a long document into overlapping chunks at paragraph boundaries.

    Keeps each chunk under MAX_CHUNK_CHARS while trying to break at
    double-newlines (paragraph boundaries) for cleaner splits.
    """
    if len(text) <= MAX_CHUNK_CHARS:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + MAX_CHUNK_CHARS
        if end >= len(text):
            chunks.append(text[start:])
            break
        # Try to break at a paragraph boundary
        boundary = text.rfind("\n\n", start, end)
        if boundary == -1 or boundary <= start:
            boundary = text.rfind("\n", start, end)
        if boundary == -1 or boundary <= start:
            boundary = end  # hard cut
        chunks.append(text[start:boundary])
        start = max(boundary - CHUNK_OVERLAP_CHARS, start + 1)
    return chunks


def invoke_bedrock(
    text: str,
    model_id: Optional[str] = None,
    region_name: Optional[str] = None,
    max_tokens: int = 1024,
    temperature: float = 0.3,
    max_bullet_points: int = 7,
    user_request: str = "",
    # Legacy params for backward compatibility
    mode: str = "summarize",
    user_query: str = "",
) -> str:
    """
    Send input text to AWS Bedrock and return the analysis result.

    The system automatically understands the user's intent from their
    natural language request — no manual mode selection needed.
    Automatically chunks large documents and merges results.

    Args:
        text: Raw text to analyze.
        model_id: Bedrock model ID. If None, uses DEFAULT_MODEL_ID.
        region_name: AWS region. If None, uses default from env or boto3.
        max_tokens: Maximum tokens in the model response.
        temperature: Lower = more deterministic; 0.2–0.4 is good for summarization.
        max_bullet_points: Hint for prompt (max bullet points in summary).
        user_request: What the user wants (free-form). If empty, defaults to summarization.
        mode: Legacy — ignored when user_request is provided.
        user_query: Legacy — used as fallback if user_request is empty.

    Returns:
        The analysis result text string.

    Raises:
        Exception: On Bedrock API or credential errors.
    """
    model_id = model_id or DEFAULT_MODEL_ID
    client = get_bedrock_client(region_name=region_name)
    system_prompt = SYSTEM_PROMPT

    # Resolve the effective request (new param > legacy param)
    effective_request = user_request.strip() or user_query.strip()

    # Split large documents into chunks
    chunks = _split_into_chunks(text)

    if len(chunks) == 1:
        # Single chunk — process directly
        user_prompt = build_user_prompt(
            text, user_request=effective_request, max_bullet_points=max_bullet_points,
        )
        try:
            return _invoke_model(client, model_id, system_prompt, user_prompt, max_tokens, temperature)
        except ClientError as e:
            _handle_client_error(e, model_id, region_name)
            raise
        except EndpointConnectionError:
            _handle_connection_error(region_name)
            raise

    # Multiple chunks — process each then merge
    chunk_results: list[str] = []
    for i, chunk in enumerate(chunks, 1):
        print(f"  Processing chunk {i}/{len(chunks)}...", file=sys.stderr)
        user_prompt = build_user_prompt(
            chunk, user_request=effective_request, max_bullet_points=max_bullet_points,
        )
        result = _invoke_model(client, model_id, system_prompt, user_prompt, max_tokens, temperature)
        chunk_results.append(result)

    # Merge chunk results into final output
    print("  Merging chunk results...", file=sys.stderr)
    merge_prompt = build_chunk_merge_prompt(chunk_results, user_request=effective_request)
    try:
        return _invoke_model(client, model_id, system_prompt, merge_prompt, max_tokens, temperature)

    except ClientError as e:
        _handle_client_error(e, model_id, region_name)
        raise
    except EndpointConnectionError:
        _handle_connection_error(region_name)
        raise


def _handle_client_error(e, model_id, region_name):
    """Print helpful error messages for common Bedrock API errors."""
    error_code = e.response["Error"]["Code"]
    if error_code == "AccessDeniedException":
        print(
            f"\n[ERROR] Access denied for model '{model_id}'.\n"
            "Fix: Enable the model in Bedrock console → Model access.\n"
            "Also ensure your IAM user/role has 'bedrock:InvokeModel' permission.\n"
            "See docs/IAM_SETUP.md for details.",
            file=sys.stderr,
        )
    elif error_code == "ValidationException":
        print(
            f"\n[ERROR] Invalid model ID: '{model_id}'.\n"
            f"Available models: {', '.join(SUPPORTED_MODELS.keys())}",
            file=sys.stderr,
        )
    elif error_code == "ThrottlingException":
        print(
            "\n[ERROR] Request throttled. Too many requests to Bedrock.\n"
            "Fix: Wait a moment and try again.",
            file=sys.stderr,
        )
    else:
        print(f"\n[ERROR] Bedrock API error: {e}", file=sys.stderr)


def _handle_connection_error(region_name):
    """Print connection error message."""
    print(
        f"\n[ERROR] Cannot connect to Bedrock in region '{region_name or 'us-east-1'}'.\n"
        "Fix: Check your internet connection and verify the region supports Bedrock.",
        file=sys.stderr,
    )


# ---------------------------------------------------------------------------
# CLI and main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="AI Document Assistant — Analyze text using AWS Bedrock LLMs.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Available model shortcuts:
  nova-pro         (default, recommended — Amazon Nova Pro)
  nova-lite        (fast & cheap — Amazon Nova Lite)
  nova-micro       (fastest text-only — Amazon Nova Micro)
  claude-sonnet-4  (Anthropic Claude Sonnet 4 — requires use-case form)

The system automatically understands your request. Examples:
  python3 run_summarizer.py --file paper.txt
  python3 run_summarizer.py --file paper.txt --request "What are the key findings?"
  python3 run_summarizer.py --file paper.txt --request "Explain this in simple terms"
  python3 run_summarizer.py --file paper.txt --request "What methodology was used?"
  python3 run_summarizer.py --file paper.txt --request "List all statistics mentioned"
  python3 run_summarizer.py --text "Your text" --model nova-lite
""",
    )
    parser.add_argument(
        "--text",
        type=str,
        help="Raw text to analyze (use this or --file).",
    )
    parser.add_argument(
        "--file",
        type=Path,
        help="Path to a file containing text to analyze.",
    )
    parser.add_argument(
        "--request", "-r",
        type=str,
        default="",
        help="What you want to know — the AI understands your intent automatically. If empty, defaults to summarization.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model shortcut or Bedrock ID. Default: nova-pro.",
    )
    parser.add_argument(
        "--region",
        type=str,
        default=None,
        help="AWS region (e.g. us-east-1). Default: from env or us-east-1.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=1024,
        help="Maximum tokens in the response (default: 1024).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.3,
        help="Model temperature 0–1 (default: 0.3).",
    )
    parser.add_argument(
        "--max-bullet-points",
        type=int,
        default=7,
        help="Suggested max bullet points for summaries (default: 7).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional file path to write the result.",
    )
    args = parser.parse_args()

    # Resolve model shortcut → full Bedrock model ID
    model_id = args.model
    if model_id and model_id in MODEL_SHORTCUTS:
        model_id = SUPPORTED_MODELS[MODEL_SHORTCUTS[model_id]]
    elif model_id and model_id in SUPPORTED_MODELS:
        model_id = SUPPORTED_MODELS[model_id]

    # Resolve input text
    if args.text:
        input_text = args.text
    elif args.file:
        if not args.file.is_file():
            print(f"[ERROR] File not found: {args.file}", file=sys.stderr)
            sys.exit(1)
        input_text = args.file.read_text(encoding="utf-8", errors="replace")
    else:
        print("[ERROR] Provide either --text or --file.\n", file=sys.stderr)
        parser.print_help(sys.stderr)
        sys.exit(1)

    if not input_text.strip():
        print("[ERROR] Input text is empty.", file=sys.stderr)
        sys.exit(1)

    # Display info
    display_model = model_id or DEFAULT_MODEL_ID
    print(f"\n  Model   : {display_model}")
    print(f"  Region  : {args.region or os.environ.get('AWS_REGION', 'us-east-1')}")
    print(f"  Input   : {len(input_text)} characters")
    if args.request:
        print(f"  Request : {args.request}")
    else:
        print(f"  Request : (auto-summarize)")
    print()
    print("Sending request to AWS Bedrock...", file=sys.stderr)

    try:
        result = invoke_bedrock(
            text=input_text,
            model_id=model_id,
            region_name=args.region,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            max_bullet_points=args.max_bullet_points,
            user_request=args.request,
        )
    except Exception as e:
        print(f"\n[ERROR] {e}", file=sys.stderr)
        sys.exit(1)

    print("=" * 60)
    print("  RESULT")
    print("=" * 60)
    print()
    print(result)
    print()
    print("=" * 60)

    if args.output:
        args.output.write_text(result, encoding="utf-8")
        print(f"\nResult saved to: {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
