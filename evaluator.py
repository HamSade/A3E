import openai
from pydantic import BaseModel, Field
from typing import List, Dict, Any

class EvaluatorOutput(BaseModel):
    execution_success: bool = Field(description="Did the final query execute successfully?")
    validity_score: int = Field(description="Does the conclusion logically follow from the data? (int 1-10)")
    novelty_score: int = Field(description="Is this a trivial statistic or a genuine operational insight? (int 1-10)")
    critique: str = Field(description="A concise, 2-sentence justification of the scores.")
    is_approved: bool = Field(description="True if validity > 7 and novelty > 6.")

class EvaluatorAgent:
    def __init__(self, api_key: str, model: str = "gpt-4o-2024-08-06"):
        """Initializes the Evaluator Agent."""
        self.client = openai.OpenAI(api_key=api_key)
        self.model = model
        
    def evaluate(self, schema: str, query_sequence: List[Dict[str, Any]], final_result: str) -> EvaluatorOutput:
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
        for step in query_sequence:
            sequence_str += f"\n--- Step {step['step']} ---\n"
            sequence_str += f"Query:\n{step['query']}\n"
            # Show a shortened result if it's too long
            res = step['result']
            sequence_str += f"Result preview:\n{res[:1000]}...\n" if len(res) > 1000 else f"Result:\n{res}\n"
            
        user_prompt = f"""Please review the Analyst Agent's complete thought process and final result.

Thought Process:
{sequence_str}

Final Extracted Result:
{final_result[:2000]}

Evaluate the execution success, validity, and novelty of this insight. Provide your response as the requested structured JSON.
"""
        
        # Use beta API for structured outputs via parse
        response = self.client.beta.chat.completions.parse(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            response_format=EvaluatorOutput,
            temperature=0.0  # Strict, deterministic output
        )
        
        return response.choices[0].message.parsed
