# Project Report: Text Summarization Using LLM and AWS Bedrock

**Project Title:** Text Summarization Using LLM and AWS Bedrock  
**Domain:** Cloud AI/ML Engineering  
**Suitable for:** Project report, viva explanation, demo presentation

---

## 1. Introduction

### 1.1 Overview

This project implements an **automated text summarization system** using **Large Language Models (LLMs)** on **Amazon Bedrock**. The system accepts long-form text, sends it to a foundation model (Claude or Amazon Titan) via the AWS SDK (boto3), and returns a concise, structured summary that preserves key ideas and minimizes hallucinations.

### 1.2 Objective

- Build a working summarization pipeline using AWS Bedrock and Python (boto3).
- Apply prompt engineering so that summaries are faithful, concise, and structured.
- Demonstrate integration with AWS services: Bedrock, IAM, and optional Lambda/S3/EC2.

### 1.3 Scope

- **In scope:** Input text → Bedrock (Claude or Titan) → summarized output; clear code, prompts, and documentation.
- **Out of scope (optional):** REST API (Lambda + API Gateway), S3 pipeline, streaming, and formal evaluation metrics.

---

## 2. System Architecture

### 2.1 High-Level Flow

```
User/App (input text)
        │
        ▼
Python client (boto3)
        │
        ├── IAM credentials (env / profile)
        │
        ▼
AWS Bedrock (Claude / Titan)
        │
        ▼
Summarized text (display / file / API)
```

### 2.2 Components

| Component | Role |
|-----------|------|
| **Input** | Raw text from user, file, or application |
| **Python client** | Builds prompt, calls Bedrock Runtime API, parses response |
| **IAM** | Authenticates and authorizes Bedrock API calls |
| **Bedrock** | Hosts the LLM; runs inference and returns generated text |
| **Output** | Summary shown to user or saved to file/S3 |

### 2.3 Optional Extensions

- **Lambda:** Wrap summarization in a function; trigger via API Gateway or events.
- **S3:** Store inputs in S3; trigger summarization on upload; save summaries back to S3.
- **EC2:** Run the Python app on EC2 for batch or long-running workloads.

---

## 3. AWS Services Used

### 3.1 Amazon Bedrock

- **Purpose:** Host foundation models (Claude, Titan) and expose them via APIs.
- **Usage:** We call `InvokeModel` (or `InvokeModelWithResponseStream`) with a JSON body containing the prompt and parameters.
- **Setup:** Enable desired models under “Model access” in the Bedrock console.

### 3.2 IAM

- **Purpose:** Identity and access management for AWS.
- **Usage:** A user or role must have permission to call `bedrock:InvokeModel` (and optionally `bedrock:InvokeModelWithResponseStream`) for the model ARN used.
- **Example policy (minimal):** Allow `bedrock:InvokeModel` on the specific model resource.

### 3.3 Lambda (Optional)

- **Purpose:** Run summarization logic without managing servers.
- **Usage:** Deploy the summarizer code as a Lambda function; trigger via API Gateway, S3 events, or other event sources.

### 3.4 EC2 (Optional)

- **Purpose:** Run the Python application on a virtual server.
- **Usage:** For batch jobs or a long-running API when Lambda limits are not suitable.

### 3.5 S3 (Optional)

- **Purpose:** Store input documents and output summaries.
- **Usage:** Event-driven pipeline: upload document → Lambda triggered → summarization → save summary to S3.

---

## 4. Prompt Engineering Strategy

### 4.1 Goals

- **Preserve key ideas:** Main facts, conclusions, and entities must appear in the summary.
- **Avoid hallucinations:** Do not add information not present in the source.
- **Structured output:** Use a fixed format (e.g., bullet points) for consistency.

### 4.2 Strategy

1. **System/instruction prompt:** Define the assistant’s role (“summarization assistant”) and rules (“do not add information not in the source”, “use bullet points”).
2. **User prompt:** Provide the raw text and explicit instructions (e.g., “Summarize in at most N bullet points”).
3. **Constraints:** Max length, format (bullets/paragraph), and “do not invent facts”.
4. **Optional:** Few-shot examples to steer style and length.

### 4.3 Implementation

- **System prompt:** Stored in `config/prompts.py`; defines role and rules.
- **User prompt:** Built by `build_user_prompt()`: instruction + delimiter + raw text + “Summary:”.
- **Parameters:** `max_tokens`, `temperature` (e.g. 0.3), and `max_bullet_points` control length and style.

---

## 5. Implementation (Python + boto3)

### 5.1 Key Steps

1. **Client:** `boto3.client("bedrock-runtime", region_name=...)` using default credentials (env or profile).
2. **Request body:** Depends on model:
   - **Claude:** `anthropic_version`, `max_tokens`, `system`, `messages`, `temperature`.
   - **Titan:** `inputText`, `textGenerationConfig` (maxTokenCount, temperature, etc.).
3. **Invoke:** `client.invoke_model(ModelId=..., Body=json.dumps(body), ...)`.
4. **Response:** Parse `response["body"]`; for Claude read `content[].text`, for Titan read `results[0].outputText`.

### 5.2 File Structure

- **`src/summarizer.py`:** Main logic (client, Claude/Titan invocation, CLI).
- **`config/prompts.py`:** System prompt, user prompt builder, model IDs.

### 5.3 Usage

```bash
# From project root
pip install -r requirements.txt

# Summarize inline text
python src/summarizer.py --text "Your long text here"

# Summarize from file
python src/summarizer.py --file examples/sample_input.txt

# Optional: save summary to file
python src/summarizer.py --file examples/sample_input.txt --output summary.txt

# Optional: use Titan and region
python src/summarizer.py --file input.txt --model amazon.titan-text-express-v1 --region us-east-1
```

---

## 6. Example Input and Output

### 6.1 Example Input

(See `examples/sample_input.txt`.)

```
Amazon Web Services (AWS) is a comprehensive cloud platform offering over 200 services 
including compute, storage, databases, and machine learning. AWS Bedrock is a fully managed 
service that provides access to foundation models from AI21 Labs, Anthropic, and Amazon. 
With Bedrock, you can build and scale generative AI applications without managing 
infrastructure. Key benefits include security, privacy, and the ability to customize 
models with your own data. Bedrock supports both batch and real-time inference. 
Text summarization is one of the many use cases...
```

### 6.2 Example Output

(See `examples/sample_output.txt`.)

- AWS is a broad cloud platform with 200+ services (compute, storage, databases, ML).
- AWS Bedrock is a fully managed service for foundation models from AI21, Anthropic, and Amazon.
- Enables building and scaling generative AI apps without managing infrastructure.
- Benefits: security, privacy, and customization with your data.
- Supports batch and real-time inference.
- Summarization use case: send long text to Claude or Titan and get concise, faithful summaries.
- This project uses boto3 to invoke Bedrock from Python for summarization.

---

## 7. Advantages of Using AWS Bedrock

- **Managed service:** No GPU or model hosting; Bedrock handles scaling and availability.
- **Multiple models:** Claude, Titan, and others via one API; easy to compare or switch.
- **Security and compliance:** Data in your AWS account and region; supports VPC and encryption.
- **Unified pattern:** Same InvokeModel-style API across models with small code changes.
- **Cost:** Pay per inference; no idle capacity for variable workloads.
- **Enterprise:** IAM, CloudTrail, and integration with Lambda, S3, and other AWS services.

---

## 8. Limitations and Future Enhancements

### 8.1 Limitations

- **Token limits:** Long documents may require chunking; single-call context is bounded.
- **Latency:** Depends on model and input size.
- **Region/model availability:** Not all models in all regions.
- **Cost:** High volume or very long inputs can increase cost; monitoring recommended.

### 8.2 Future Enhancements

- **Chunking + merge:** Split long documents, summarize chunks, then summarize chunk summaries (map-reduce).
- **Lambda + API Gateway:** Expose summarization as a REST API.
- **S3 pipeline:** Upload → Lambda → summarization → save summary to S3.
- **Streaming:** Use `InvokeModelWithResponseStream` for token-by-token output.
- **Multiple styles:** “Brief”, “detailed”, or “bullet-only” via prompt parameters.
- **Evaluation:** ROUGE/BERTScore against reference summaries for quality metrics.

---

## 9. Conclusion

This project delivers a complete, working text summarization pipeline using AWS Bedrock and Python. It includes a clear architecture, prompt engineering for faithful and structured summaries, well-commented code, example input/output, and documentation suitable for a project report, viva, and demo.

---

*End of Project Report*
