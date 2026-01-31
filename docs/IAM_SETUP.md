# IAM Setup for AWS Bedrock Summarization

This document describes the minimal IAM permissions needed to run the Text Summarization project with AWS Bedrock.

## 1. Enable Model Access in Bedrock

1. Open **Amazon Bedrock** in the AWS Console.
2. In the left menu, go to **Model access** (under "Getting started" or "Foundation models").
3. Click **Manage model access**.
4. Enable at least one of:
   - **Claude 3 Sonnet** (Anthropic)
   - **Claude 3 Haiku** (Anthropic)
   - **Titan Text Express** (Amazon)
5. Save changes.

## 2. IAM Policy for Bedrock InvokeModel

Create an IAM policy that allows invoking the Bedrock model(s) you use.

### Option A: Single model (Claude 3 Sonnet in us-east-1)

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": [
        "bedrock:InvokeModel"
      ],
      "Resource": "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-3-sonnet-20240229-v1:0"
    }
  ]
}
```

### Option B: All Bedrock foundation models in your region

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": [
        "bedrock:InvokeModel"
      ],
      "Resource": "arn:aws:bedrock:*::foundation-model/*"
    }
  ]
}
```

Replace `*` in the Resource with your AWS account ID if you prefer to restrict to your account.

## 3. Attach Policy to User or Role

- **IAM User:** Create or select a user → Add permissions → Create inline policy or attach the policy above.
- **IAM Role:** Create a role (e.g. for EC2 or Lambda) → Attach the policy above.

## 4. Credentials for Local Development

- **Option 1:** Configure AWS CLI and use a named profile:
  ```bash
  aws configure --profile bedrock-summarizer
  ```
  Then set `AWS_PROFILE=bedrock-summarizer` when running the script.

- **Option 2:** Set environment variables:
  ```bash
  set AWS_ACCESS_KEY_ID=your_access_key
  set AWS_SECRET_ACCESS_KEY=your_secret_key
  set AWS_REGION=us-east-1
  ```

- **Option 3:** If running on EC2 or Lambda, attach the IAM role to the instance/function; no keys needed.

## 5. Region

Bedrock model availability varies by region. Common regions:

- **us-east-1** – Good model availability (Claude, Titan).
- **us-west-2** – Also commonly used.

Set `AWS_REGION` or use `--region us-east-1` when running the summarizer.
