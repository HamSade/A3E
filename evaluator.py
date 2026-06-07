import openai
from pydantic import BaseModel, Field
from typing import List, Dict, Any
from models import ReasoningStep, TrajectoryEvaluation

class EvaluatorOutput(BaseModel):
    execution_success: bool = Field(description="Did the final query execute successfully?")
    validity_score: int = Field(description="Does the conclusion logically follow from the data? (int 1-10)")
    novelty_score: int = Field(description="Is this a trivial statistic or a genuine operational insight? (int 1-10)")
    critique: str = Field(description="A concise, 2-sentence justification of the scores.")
    is_approved: bool = Field(description="True if validity > 7 and novelty > 6.")
    trajectory_evaluation: TrajectoryEvaluation = Field(description="Evaluation of the agent's step-by-step reasoning path.")

class EvaluatorAgent:
    def __init__(self, api_key: str, base_url: str = None, model: str = "gpt-4o"):
        """Initializes the Evaluator Agent."""
        self.client = openai.OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        
    def evaluate(self, schema: str, trajectory: List[ReasoningStep], final_result: str) -> EvaluatorOutput:
        """
        Acts as an algorithmic judge. 
        Receives the schema, Analyst's thought sequence, and final data result.
        Enforces a strict Pydantic output schema.
        """
        system_prompt = f"""You are the Evaluator Agent, acting as an algorithmic judge for data analysis.
Your job is to evaluate the reasoning and data-extraction capabilities of an Analyst Agent.
You will strictly follow the output schema provided.

Dataset Schema Context:
{schema}
"""
        
        # Prepare the thought sequence to evaluate reasoning
        sequence_str = ""
        for step in trajectory:
            sequence_str += f"\n--- Step {step.step_number} ---\n"
            sequence_str += f"Rationale: {step.agent_rationale}\n"
            sequence_str += f"Query:\n{step.generated_sql}\n"
            sequence_str += f"Status: {step.execution_status}\n"
            
            res = step.execution_output_summary
            sequence_str += f"Result preview:\n{res[:300]}...\n" if len(res) > 300 else f"Result:\n{res}\n"
            
        user_prompt = f"""Please review the Analyst Agent's complete thought process and final result.

Thought Process:
{sequence_str}

Final Extracted Result:
{final_result[:500]}

Evaluate the execution success, validity, and novelty of this insight. Provide your response as the requested structured JSON.
"""
        
        import json
        schema_json = EvaluatorOutput.model_json_schema()
        system_prompt += f"\n\nYou MUST return a valid JSON object matching exactly this JSON schema:\n{json.dumps(schema_json)}"

        import time
        response = None
        retries = 3
        for attempt in range(retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    response_format={"type": "json_object"},
                    temperature=0.0  # Strict, deterministic output
                )
                break
            except Exception as e:
                if "429" in str(e) or "rate limit" in str(e).lower():
                    if attempt < retries - 1:
                        time.sleep(30)
                        continue
                raise e
        
        return EvaluatorOutput.model_validate_json(response.choices[0].message.content)
