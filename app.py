"""
AI Document Assistant - Streamlit Web UI.

Smart document analysis: the AI automatically understands your request.
Just paste/upload a document, type what you want, and get results.

Launch:
    python3 -m streamlit run app.py
"""

import os
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

# Ensure project root is on path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

# Load .env for AWS region and optional credentials
load_dotenv(PROJECT_ROOT / ".env", override=False)

from config.prompts import DEFAULT_MODEL_ID, SUPPORTED_MODELS
from src.summarizer import invoke_bedrock


def apply_streamlit_secrets() -> str:
    """Copy Streamlit secrets into environment variables for boto3."""
    secrets_map = {
        "AWS_ACCESS_KEY_ID": "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY": "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN": "AWS_SESSION_TOKEN",
        "AWS_REGION": "AWS_REGION",
        "AWS_DEFAULT_REGION": "AWS_DEFAULT_REGION",
    }

    region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "us-east-1"
    for secret_name, env_name in secrets_map.items():
        secret_value = st.secrets.get(secret_name)
        if secret_value and not os.environ.get(env_name):
            os.environ[env_name] = str(secret_value)

    return os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or region


DEFAULT_REGION = apply_streamlit_secrets()
HAS_AWS_CREDS = bool(
    os.environ.get("AWS_ACCESS_KEY_ID") and os.environ.get("AWS_SECRET_ACCESS_KEY")
)

# ---------------------------------------------------------------------------
# Page configuration & custom CSS to reduce gaps
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Document Assistant",
    page_icon=":material/smart_toy:",
    layout="centered",
)

st.markdown(
    """
    <style>
    /* Reduce top padding */
    .block-container { padding-top: 1.5rem; padding-bottom: 1rem; }
    /* Tighten spacing between elements */
    .stMarkdown { margin-bottom: -0.3rem; }
    div[data-testid="stVerticalBlock"] > div { gap: 0.4rem; }
    /* Compact metrics */
    div[data-testid="stMetric"] { padding: 0.3rem 0; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Header (compact)
# ---------------------------------------------------------------------------
st.markdown("## AI Document Assistant")
st.caption(
    "Powered by AWS Bedrock  |  Amazon Nova & Claude LLMs  |  "
    "The AI automatically understands what you need."
)

# ---------------------------------------------------------------------------
# Sidebar - settings
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Settings")

    if HAS_AWS_CREDS:
        st.success("AWS credentials loaded")
    else:
        st.warning("Add AWS secrets in Streamlit Cloud before deploying")

    model_choice = st.selectbox(
        "Model",
        options=list(SUPPORTED_MODELS.keys()),
        index=0,
        help="Nova Pro is recommended — works instantly without extra setup.",
    )
    model_id = SUPPORTED_MODELS[model_choice]

    region = st.text_input("AWS Region", value=DEFAULT_REGION)

    temperature = st.slider(
        "Temperature", min_value=0.0, max_value=1.0, value=0.3, step=0.1,
        help="Lower = more factual. Higher = more creative.",
    )

    st.divider()
    st.markdown(
        "**Example requests:**\n"
        "- Summarize this\n"
        "- What are the key findings?\n"
        "- Explain in simple terms\n"
        "- What methodology was used?\n"
        "- List all statistics\n"
        "- Leave empty for auto-summary"
    )

# ---------------------------------------------------------------------------
# Main content: two-row layout (top = input, bottom = output)
# ---------------------------------------------------------------------------

# --- Row 1: Document input + request (compact) ---
tab_paste, tab_upload = st.tabs(["Paste Text", "Upload File"])

input_text = ""

with tab_paste:
    input_text = st.text_area(
        "Document",
        height=160,
        placeholder="Paste your article, research paper, report, or any text here...",
    )

with tab_upload:
    uploaded_file = st.file_uploader("Upload a .txt file", type=["txt"])
    if uploaded_file is not None:
        input_text = uploaded_file.read().decode("utf-8", errors="replace")
        st.text_area("Preview", input_text[:1500], height=120, disabled=True)
        if len(input_text) > 1500:
            st.caption(f"Showing first 1,500 of {len(input_text):,} characters")

# --- Request input ---
if "user_request_override" not in st.session_state:
    st.session_state.user_request_override = ""

user_request = st.text_input(
    "What would you like to know?",
    value=st.session_state.user_request_override,
    placeholder="e.g. What are the key findings?  /  Explain simply  /  Leave empty for summary",
)

if st.session_state.user_request_override:
    st.session_state.user_request_override = ""

# Quick actions (compact row)
c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    if st.button("Summarize", use_container_width=True):
        st.session_state.user_request_override = "Summarize this document"
        st.rerun()
with c2:
    if st.button("Key Findings", use_container_width=True):
        st.session_state.user_request_override = "What are the key findings and conclusions?"
        st.rerun()
with c3:
    if st.button("Explain", use_container_width=True):
        st.session_state.user_request_override = "Explain this in simple, easy-to-understand language"
        st.rerun()
with c4:
    if st.button("Extract Data", use_container_width=True):
        st.session_state.user_request_override = "Extract all important data points and statistics"
        st.rerun()
with c5:
    if st.button("Q and A", use_container_width=True):
        st.session_state.user_request_override = ""
        st.rerun()

# --- Analyze button ---
if st.button("Analyze Document", type="primary", use_container_width=True):

    if not input_text.strip():
        st.error("Please enter or upload some text first.")
    else:
        with st.spinner(f"Processing with {model_choice}..."):
            try:
                result = invoke_bedrock(
                    text=input_text,
                    model_id=model_id,
                    region_name=region,
                    temperature=temperature,
                    user_request=user_request,
                )

                st.success("Done")

                # --- Row 2: Response (immediately visible) ---
                st.markdown("#### Result")
                st.markdown(result)

                # Compact metrics row
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Input", f"{len(input_text):,} chars")
                m2.metric("Response", f"{len(result):,} chars")
                ratio = round(len(result) / len(input_text) * 100, 1) if input_text else 0
                m3.metric("Ratio", f"{ratio}%")
                with m4:
                    st.download_button("Download", data=result, file_name="result.txt", mime="text/plain")

            except Exception as e:
                error_msg = str(e)
                st.error(f"Error: {error_msg}")

                if "use case details" in error_msg.lower() or "ResourceNotFoundException" in error_msg:
                    st.warning(
                        "This model requires Anthropic use-case form submission. "
                        "Switch to **Amazon Nova Pro (Best)** in the sidebar."
                    )
                elif "AccessDenied" in error_msg:
                    st.info(
                        "Access denied. Enable the model in Bedrock console > Model access, "
                        "and ensure IAM has bedrock:InvokeModel permission."
                    )
                else:
                    st.info(
                        "Common fixes: add AWS secrets in Streamlit Cloud or run aws configure locally, "
                        "check internet, try a different model, or see docs/IAM_SETUP.md."
                    )
