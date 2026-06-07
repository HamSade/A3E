# A3E: Automated Agentic Analytics & Evaluator

A3E is a lightweight, agentic data analytics application built with Streamlit. It uses a dual-agent architecture to autonomously explore, query, and evaluate datasets using SQL.

## Architecture & Design (Actor-Critic Framework)

A3E relies on a specialized division of labor, operating as a closed-loop reflective optimization system:

1. **Streamlit UI (`app.py`)**: Provides a seamless frontend to configure LLM providers (Groq, OpenAI, or local Ollama), ingest datasets, and orchestrate the **Reflection Loop**. It visualizes the autonomous agent flow via hierarchical **Reasoning Trees** separated into distinct reflection turns.
2. **Data Models (`models.py`)**: Defines Pydantic schemas (`ReasoningStep`, `TrajectoryEvaluation`) for strict structural state-tracking.
3. **Data Engine (`data_engine.py`)**: Uses DuckDB to ingest CSV files into an in-memory SQL database. It provides an execution environment for the agents and automatically extracts schema and sample rows for context.
4. **Analyst Agent (The Actor) (`analyst.py`)**: The explorer. Given the dataset schema, it iteratively writes SQL queries. If it encounters an error, it injects its complete history of previous `ReasoningStep` logic directly into the next prompt to guarantee context-aware progression (up to 3 sequential steps per turn).
5. **Evaluator Agent (The Critic) (`evaluator.py`)**: The judge. It reviews the Analyst's final insight alongside its entire trajectory sequence. It enforces a strict Pydantic JSON output to deliver both a **Trajectory Audit** (Path Efficiency, Context Adherence) and final validity/novelty scores.
6. **Closed-Loop Reflection**: If the Evaluator rejects the Analyst's output, the system automatically triggers a reflection turn (up to `MAX_REFLECTION_TURNS = 2`). The Evaluator's critique is injected into the Analyst's system prompt, forcing it to explicitly address the feedback, modify its exploration path, and generate an aligned/optimized insight.
7. **Meta-Evaluation Harness (`eval_harness.py`)**: A parallel batch execution engine to A/B test system prompts and model configurations against dataset subsets, tracking metrics like Novelty, Validity, Reflection Trigger Rate, and Latency for automated Harness Recommendations.
8. **Meta-Reflector (`meta_reflector.py`)**: An advanced automated prompt optimization module. It consumes batch failure traces from the Harness Optimizer and utilizes a dedicated LLM to pinpoint systemic bottlenecks, autonomously proposing Git-style diff patches for system prompt injection.

## Features
- **Harness Optimizer (A/B Eval)**: A dedicated meta-evaluation tab to compare two distinct Agent Harness configurations side-by-side. Inject custom system prompts, mix and match LLMs, and race them against the same data subset to discover optimal behavior and lower latency.
- **Meta-Reflector (Automated Prompt Optimization)**: Replaces trial-and-error prompt engineering. Analyze failed trajectories from your baseline variant, get a concise breakdown of the agent's core logical bottlenecks, and receive an auto-generated Git-style system prompt patch to fix them.
- **Actor-Critic Reflection Loop**: Fully closed-loop optimization where the Critic's rejection notice triggers a specialized execution turn. The Analyst agent receives the critique and past trajectory context to self-correct and improve its scores dynamically.
- **Multi-Provider Support**: Switch easily between:
  - **Groq (Free Tier)**: Uses the lightning-fast `llama-3.3-70b-versatile` model.
  - **OpenRouter (Free Models)**: Access powerful open-weights endpoints (like `llama-3.2-3b-instruct:free` and `gemma-4-31b-it:free`) entirely for free.
  - **OpenAI**: Uses `gpt-4o-mini` and `gpt-4o`.
  - **Ollama**: For completely local, offline execution using `llama3.2`.
- **Graceful Rate Limit Handling**: Automatic timeout and retry backoff loops built into the agent clients to safely pause and wait out `429 Rate Limit Errors` on free-tier APIs without crashing the evaluation loop.
- **Reasoning Tree Visualization**: Observe the Analyst agent's internal monologue mapped out sequentially with clear visual success/failure indicators across multiple reflection turns.
- **Trajectory Evaluation**: A dedicated audit dashboard assessing not just the final result, but the logical sequence (Path Efficiency and Context Adherence) of the agent's engineering process.
- **Agentic Iteration**: Self-correcting SQL generation that adapts to the data structure dynamically.
- **Built-in Datasets**: One-click download of public agent trace datasets. A3E dynamically paginates and downloads 2,000 rows from `narcolepticchicken/agent-cost-traces` via the Hugging Face Datasets API.

## Getting Started

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run the application:
```bash
streamlit run app.py
```

3. Configure your LLM provider in the sidebar. For a free and fast setup, select **Groq (Free Cloud API)** and provide your Groq API Key.
4. Upload your own CSV file, or click **"⬇️ Download 'narcolepticchicken/agent-cost-traces' (HuggingFace)"** to pull 2,000 rows of synthetic agent training data.
5. Use the **Single Run (Actor-Critic)** tab to perform a deep analysis, or switch to the **Harness Optimizer (A/B Eval)** tab to A/B test system prompts and models against a subset of your data to optimize validity, novelty, and latency.
6. Once you identify systemic failures in your baseline prompt, switch to the **Meta-Reflector** tab to auto-generate an optimized system prompt patch to apply to your variants.

## System Prompt Injection Examples

The Harness Optimizer allows you to dynamically inject instructions into the Analyst Agent's system prompt to A/B test behaviors. Here are a few examples of how to use it:

### 1. Constrain SQL Syntax
Test if forcing cleaner, more readable SQL leads to fewer errors:
* **Variant A:** *(Leave blank)*
* **Variant B:** `"Do not use subqueries. You must ALWAYS use Common Table Expressions (CTEs) and use clear, descriptive aliases for all tables."`

### 2. Guide the Analytical Focus
Steer the agent to focus on specific business logic instead of trivial correlations:
* **Variant A:** *(Leave blank)*
* **Variant B:** `"Your analysis MUST focus exclusively on identifying anomalies, outliers, or unexpected spikes in the cost or latency metrics. Ignore user demographic data."`

### 3. Force a Specific Reasoning Framework
Test if chain-of-thought prompting improves the agent's final insight:
* **Variant A:** *(Leave blank)*
* **Variant B:** `"Before writing any SQL, you must explicitly outline 3 different hypotheses for what might be interesting in this data. Then, select the best hypothesis and write the SQL query for it."`

### 4. Dial in the Complexity
Test whether simple or complex queries yield better results for your specific data:
* **Variant A:** `"Keep queries incredibly simple. Use basic aggregations (COUNT, SUM, AVG) and avoid complex joins or window functions."`
* **Variant B:** `"You are a senior data scientist. Always attempt to use advanced SQL features like window functions, rolling averages, and statistical aggregations to find deep, non-obvious insights."`

## Security & Deployment

A3E is designed with a **Bring Your Own Key (BYOK)** architecture. 
* **Zero Hardcoded Keys**: The application natively masks and injects API keys strictly through the Streamlit sidebar (`type="password"`). 
* **Safe to Host**: You can confidently deploy this application publicly. Visitors will be forced to provide their own API keys, protecting your billing quotas.
* **Ephemeral Data**: Uploaded CSVs are loaded directly into an isolated, in-memory DuckDB instance and are cleared out the moment the session ends or restarts.

### Deploying to Streamlit Community Cloud
You can deploy A3E globally for free in just a few clicks:
1. Push this repository to your public GitHub account.
2. Go to [Streamlit Community Cloud](https://share.streamlit.io/) and log in with GitHub.
3. Click **"New app"**.
4. Select your `A3E` repository and set the Main file path to `app.py`.
5. Click **"Deploy!"** 

Streamlit will automatically read `requirements.txt`, install dependencies, and host your application.

## Future Roadmap & Production Scaling

While A3E operates as a standalone Streamlit application to demonstrate closed-loop agent reasoning, scaling this system for enterprise production involves transitioning from manual A/B testing to automated prompt compilation.

### 1. Textual Gradient Descent (Feedback Descent)
Currently, the **Meta-Reflector** provides qualitative prompt patches for a human to review. The next architectural evolution is fully automating this via **Feedback Descent** ([arXiv:2511.07919](https://arxiv.org/abs/2511.07919)).
* **The Paradigm:** Instead of updating neural network weights via mathematical gradients, we update the agent's system prompt via textual gradients. 
* **The Implementation:** We treat the Evaluator Agent's structured critiques as an error signal (the "gradient"). The system runs a batch of queries, calculates the textual loss (common failure modes), and automatically backpropagates a new system prompt. This open-ended text optimization loop allows the system to continuously align its own behavior against complex databases without human prompt engineering.

### 2. Telemetry & Regression Harnessing
To support Feedback Descent in production, the open-loop Streamlit UI will be supplemented by a headless CI/CD evaluation harness:
* **Bulk Inference Pipelines:** Moving from single-file DuckDB ingestion to async batch processing across thousands of historical queries.
* **Eval Drift Monitoring:** Implementing rigid telemetry (via tools like Langfuse or Braintrust) to ensure that when a system prompt is automatically optimized for one dataset, it does not catastrophically degrade the `validity_score` on a golden dataset of known edge cases.
