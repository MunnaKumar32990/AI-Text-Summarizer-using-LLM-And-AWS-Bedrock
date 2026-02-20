# Viva / Demo Notes: Text Summarization Using LLM and AWS Bedrock

Quick reference for project viva and demo presentation.

---

## 1. Project in One Sentence

We built a text summarization system with a **Streamlit web UI** and CLI that sends long text to AWS Bedrock (Claude 3.5 Sonnet or Amazon Titan) via Python (boto3) and returns a concise, structured summary that preserves key ideas and avoids hallucinations.

---

## 2. System Flow (Explain in 30 Seconds)

1. User provides input text (paste in web UI, upload file, or CLI argument).
2. Python builds a summarization prompt (system + user) and calls Bedrock using boto3.
3. IAM credentials authenticate the request; Bedrock runs the chosen LLM.
4. The model returns generated text; we parse and display the summary (web UI or terminal).

---

## 3. AWS Services Used

| Service | Why we use it |
|--------|----------------|
| **Bedrock** | Hosts LLMs (Claude, Titan); we call InvokeModel to get summaries. |
| **IAM** | Grants permission (bedrock:InvokeModel) so our code can call Bedrock. |
| **Lambda / S3 / EC2** | Optional extensions for API, storage, or batch processing. |

---

## 4. Prompt Engineering (Key Points)

- **System prompt:** Defines the assistant as a “summarization assistant” and sets rules: preserve key ideas, do not add information not in the source, output bullet points.
- **User prompt:** Contains the raw text plus instruction: “Summarize in at most N bullet points.”
- **Why this helps:** Reduces hallucinations (faithful to source), keeps output concise and structured.

---

## 5. Code Highlights

- **boto3:** `boto3.client("bedrock-runtime")` to call Bedrock.
- **Request:** JSON body with prompt and parameters (e.g. max_tokens, temperature).
- **Claude vs Titan:** Different request/response formats; we detect model ID and call the right parser.
- **Temperature:** We use ~0.3 for more deterministic, factual summaries.

---

## 6. Example Input → Output

- **Input:** Long paragraph about AWS and Bedrock (see `examples/sample_input.txt`).
- **Output:** 5–7 bullet points capturing main ideas (see `examples/sample_output.txt`).

---

## 7. Advantages of Bedrock

- Managed: no GPU or model hosting.
- Multiple models (Claude, Titan) in one place.
- Security: data in your AWS account/region.
- Pay per use; integrates with IAM, Lambda, S3.

---

## 8. Limitations

- Token limits for long documents (may need chunking).
- Latency and cost depend on input size and model.
- Model/region availability varies.

---

## 9. Future Enhancements

- Chunk long documents and merge summaries (map-reduce).
- Expose as REST API (Lambda + API Gateway).
- S3 pipeline: upload document → trigger summarization → save summary.
- Streaming output; evaluation metrics (e.g. ROUGE).

---

## 10. Demo Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Launch Web UI (recommended for demo)
streamlit run app.py

# CLI: Summarize sample file
python run_summarizer.py --file examples/sample_input.txt

# CLI: Inline text
python run_summarizer.py --text "Your long paragraph here."

# CLI: Use specific model
python run_summarizer.py --file examples/sample_input.txt --model claude-3-haiku

# CLI: Save to file
python run_summarizer.py --file examples/sample_input.txt --output summary.txt
```

Ensure AWS credentials and Bedrock model access are configured (see `docs/IAM_SETUP.md`).
