# Text Summarization Using LLM and AWS Bedrock

**Project Title:** Text Summarization Using LLM and AWS Bedrock  
**Academic Context:** 6th Semester Project  
**Domain:** Cloud AI/ML Engineering

---

## 1. Project Overview and Objective

### Overview

This project implements an **automated text summarization system** that uses **Large Language Models (LLMs)** hosted on **AWS Bedrock** to condense long-form text into concise, structured summaries while preserving key ideas and minimizing hallucinations.

### Objective

- **Primary:** Build a production-ready summarization pipeline that accepts raw text, sends it to AWS Bedrock, and returns a high-quality summary using Claude or Amazon Titan.
- **Secondary:** Demonstrate prompt engineering for summarization (preserve key ideas, avoid hallucinations, structured output) and integrate with AWS services (Bedrock, IAM, optional Lambda/S3).

### Target Users

- Students and researchers needing quick summaries of documents
- Developers integrating summarization into applications
- Anyone evaluating AWS Bedrock for NLP tasks

---

## 2. System Architecture

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────────┐
│   User / App    │────▶│  Python Client   │────▶│   AWS Bedrock       │
│   (Input Text)  │     │  (boto3 SDK)     │     │   (Claude / Titan)  │
└─────────────────┘     └────────┬─────────┘     └──────────┬──────────┘
                                 │                          │
                                 │    IAM credentials       │  Summarized
                                 │    (env / profile)        │  output
                                 ▼                          ▼
                        ┌──────────────────┐     ┌─────────────────────┐
                        │  AWS IAM         │     │  Summarized Text    │
                        │  (Auth & Perms)  │     │  (Display / Store)  │
                        └──────────────────┘     └─────────────────────┘
```

### Flow

1. **Input:** User or application provides source text (file, API, or stdin).
2. **Client:** Python script uses **boto3** to call Bedrock with a summarization prompt.
3. **Auth:** AWS credentials (IAM user/role) authenticate the request; Bedrock validates permissions.
4. **Processing:** Bedrock runs the chosen LLM (e.g., Claude 3 Sonnet, Amazon Titan Text) and returns generated text.
5. **Output:** Summarized text is returned to the client, displayed, and optionally saved (e.g., to S3 or local file).

### Optional Extensions

- **Lambda:** Wrap the summarization logic in a Lambda function; trigger via API Gateway or S3 events.
- **S3:** Store input documents in S3, trigger summarization on upload, save summaries back to S3.
- **EC2:** Run the Python app on EC2 for batch processing or always-on API.

---

## 3. AWS Services Used

| Service | Purpose |
|--------|---------|
| **Amazon Bedrock** | Hosts foundation models (Claude, Titan). We invoke the **InvokeModel** (or **InvokeModelWithResponseStream**) API to get summaries. |
| **IAM** | Identity and access management. Create a user or role with `bedrock:InvokeModel` (and optionally `bedrock:InvokeModelWithResponseStream`) on the chosen model ARN. |
| **Lambda** (optional) | Serverless function to run summarization; can be triggered by API Gateway, S3, or events. |
| **EC2** (optional) | Virtual server to run the Python script for batch jobs or a long-running service. |
| **S3** (optional) | Store input documents and output summaries; event-driven pipeline with Lambda. |

### Minimal Setup for This Project

- **Bedrock:** Enable access to the desired model (e.g., Claude 3 Sonnet, Titan Text) in the Bedrock console (Model access in the left menu).
- **IAM:** User or role with policy allowing `bedrock:InvokeModel` for the model ARN you use.

---

## 4. Prompt Engineering Strategy for Text Summarization

### Goals

- **Preserve key ideas:** Main facts, conclusions, and entities must appear in the summary.
- **Avoid hallucinations:** Do not add information not present in the source; instruct the model to stay faithful.
- **Concise, structured output:** Fixed format (e.g., bullet points or short paragraphs) for consistency.

### Strategy

1. **System/instruction prompt:** Define the role (“You are a summarization assistant”) and rules (“Do not add information not in the source”, “Use bullet points”).
2. **User prompt:** Provide the raw text and explicit instructions (e.g., “Summarize the following in 3–5 bullet points”).
3. **Constraints:** Specify max length, format (bullets, numbered list, or paragraph), and “do not invent facts”.
4. **Optional:** Few-shot examples (one input + one ideal summary) to steer style and length.

### Example Prompt Structure (Used in Code)

- **Instruction:** “Summarize the following text. Preserve key ideas only. Do not add information that is not in the text. Output a concise, structured summary (e.g., bullet points).”
- **Input:** `<actual text>`
- **Output:** Model returns only the summary.

This keeps the model grounded and reduces hallucinations while encouraging structure.

---

## 5. Python Code (boto3 + Bedrock)

The implementation is in:

- **`src/summarizer.py`** – Main module: Bedrock client, prompt builder, invoke logic, and CLI.
- **`config/prompts.py`** – Centralized summarization prompts and model IDs.

See the **Code** section below and the files themselves for full, well-commented code.

---

## 6. Well-Commented Code and Simple Explanations

Code is documented with:

- Module-level docstrings (purpose, usage).
- Function docstrings (parameters, return values, behavior).
- Inline comments for non-obvious steps (e.g., request body format, encoding).

**Concepts used:**

- **boto3:** AWS SDK for Python; `boto3.client('bedrock-runtime')` for Bedrock inference.
- **Request body:** JSON payload with `prompt`, `max_tokens`, `temperature`, etc., as per the model’s API (e.g., Claude vs Titan).
- **Response parsing:** Read `body` from the response and decode the model’s generated text.

---

## 7. Example Input and Output

### Example Input (long text)

```
Amazon Web Services (AWS) is a comprehensive cloud platform offering over 200 services 
including compute, storage, databases, and machine learning. AWS Bedrock is a fully managed 
service that provides access to foundation models from AI21 Labs, Anthropic, and Amazon. 
With Bedrock, you can build and scale generative AI applications without managing 
infrastructure. Key benefits include security, privacy, and the ability to customize 
models with your own data. Bedrock supports both batch and real-time inference.
```

### Example Output (structured summary)

- AWS is a broad cloud platform with 200+ services (compute, storage, databases, ML).
- AWS Bedrock is a fully managed service for foundation models from AI21, Anthropic, and Amazon.
- Enables building and scaling generative AI apps without managing infrastructure.
- Benefits: security, privacy, and customization with your data.
- Supports batch and real-time inference.

---

## 8. Key Advantages of Using AWS Bedrock for This Task

- **Managed service:** No GPU or model hosting; Bedrock handles scaling and availability.
- **Choice of models:** Claude, Titan, and others in one API; easy to compare or switch.
- **Security and compliance:** Data stays in your AWS account and region; supports private VPC and encryption.
- **Unified API:** Same pattern (InvokeModel) for different models with minimal code changes.
- **Cost-effective:** Pay per inference; no idle capacity for small or variable workloads.
- **Enterprise-ready:** IAM, CloudTrail, and integration with Lambda, S3, and other AWS services.

---

## 9. Limitations and Future Enhancements

### Limitations

- **Token limits:** Long documents may need chunking; single-call context is bounded.
- **Latency:** First token and total time depend on model and input size.
- **Region/model availability:** Not all models are available in all regions.
- **Cost:** Large volumes or very long inputs can increase cost; need monitoring.

### Future Enhancements

- **Chunking + merge:** Split long documents, summarize each chunk, then summarize chunk summaries (map-reduce style).
- **Lambda + API Gateway:** Expose summarization as a REST API.
- **S3 pipeline:** Upload documents to S3 → trigger Lambda → save summary to S3.
- **Streaming:** Use `InvokeModelWithResponseStream` for token-by-token output.
- **Multiple styles:** Optional “brief”, “detailed”, or “bullet-only” via prompt parameters.
- **Evaluation:** Compare summaries with reference summaries (ROUGE/BERTScore) for quality metrics.

---

## Project Structure

```
CloudAIML/
├── README.md                 # This file
├── requirements.txt          # Python dependencies
├── config/
│   └── prompts.py            # Summarization prompts and model IDs
├── src/
│   └── summarizer.py         # Main Bedrock summarization logic and CLI
├── examples/
│   ├── sample_input.txt      # Example long text
│   └── sample_output.txt    # Example summary output
└── docs/
    └── PROJECT_REPORT.md    # Detailed report for submission/viva
```

## Quick Start

1. **Prerequisites:** Python 3.9+, AWS account, Bedrock model access, IAM credentials.
2. **Install:** `pip install -r requirements.txt`
3. **Configure:** Set `AWS_PROFILE` or `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` (and optionally `AWS_REGION`).
4. **Run:**  
   `python src/summarizer.py --text "Your long text here"`  
   or  
   `python src/summarizer.py --file examples/sample_input.txt`

---

## Streamlit Community Cloud Deployment

This project is ready to deploy on Streamlit Community Cloud because the web app entrypoint is the root file `app.py`.

### 1. Push the project to GitHub

Make sure these files are in your repository:

- `app.py`
- `requirements.txt`
- `runtime.txt`

Do **not** commit `.env`.

### 2. Create the Streamlit app

1. Open Streamlit Community Cloud.
2. Sign in with GitHub.
3. Click **Create app**.
4. Select this repository.
5. Set the main file path to `app.py`.
6. Deploy.

### 3. Add secrets in Streamlit Cloud

In the app dashboard, open **Settings -> Secrets** and add:

```toml
AWS_ACCESS_KEY_ID = "your_access_key_here"
AWS_SECRET_ACCESS_KEY = "your_secret_key_here"
AWS_REGION = "us-east-1"
```

If you use temporary credentials, also add:

```toml
AWS_SESSION_TOKEN = "your_session_token_here"
```

The app reads these secrets automatically and passes them to `boto3`.

### 4. Enable Bedrock access in AWS

Before deploying, confirm both are done:

- The IAM user or role behind the access keys has `bedrock:InvokeModel` permission.
- The Bedrock model you want to use is enabled in the AWS Bedrock console.

If you want the safest default, use **Amazon Nova Pro (Best)** in the app.

### 5. Common deployment issues

- `AccessDeniedException`: Your IAM policy or Bedrock model access is missing.
- `ResourceNotFoundException`: The selected model is not enabled in that region.
- Credentials error: Secrets were not added correctly in Streamlit Cloud.

### 6. Recommended first deployment flow

1. Deploy with `AWS_REGION = "us-east-1"`.
2. Open the app URL.
3. Choose **Amazon Nova Pro (Best)**.
4. Paste sample text and run a test.

This gives you a public URL without needing Vercel, Docker, or a separate backend.

---

*Suitable for project report, viva explanation, and demo presentation.*
