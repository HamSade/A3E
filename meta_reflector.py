import json
import os
from openai import OpenAI
from models import MetaReflectionOutput

class MetaReflectorAgent:
    def __init__(self, api_key: str, base_url: str = None, model: str = "gpt-4o"):
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        
        kwargs = {"api_key": self.api_key}
        if self.base_url:
            kwargs["base_url"] = self.base_url
            
        self.client = OpenAI(**kwargs)

    def analyze_trajectories(self, trajectories: list[dict], current_prompt: str) -> MetaReflectionOutput:
        """
        Analyzes a batch of TrajectoryEvaluation logs to identify systemic weaknesses 
        and output an optimized system prompt diff.
        """
        
        schema = MetaReflectionOutput.model_json_schema()
        
        system_prompt = f"""
        You are the Meta-Reflector Agent.
        Your objective is to act as an expert prompt engineer. You will receive a batch of agent trajectory logs (TrajectoryEvaluations) where the Actor (Analyst Agent) either failed or required multiple reflection turns to pass the Critic.
        
        You must analyze the common failure modes and identify the core bottleneck in the Analyst's behavior.
        Then, you must suggest an improvement to the Analyst's system prompt using standard Git diff syntax (lines starting with - for removals and + for additions).
        
        Respond ONLY with a JSON object that strictly adheres to the following JSON schema:
        {json.dumps(schema, indent=2)}
        
        Do not include markdown formatting or any other text outside the JSON object.
        """
        
        user_content = f"""
        Current System Prompt:
        {current_prompt}
        
        Trajectory Logs:
        {json.dumps(trajectories, indent=2)}
        """

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content}
        ]
        
        import time
        response = None
        retries = 3
        for attempt in range(retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    response_format={"type": "json_object"},
                    temperature=0.2,
                    max_tokens=2000
                )
                break
            except Exception as e:
                if "429" in str(e) or "rate limit" in str(e).lower():
                    if attempt < retries - 1:
                        time.sleep(30)
                        continue
                raise e
        
        output_dict = json.loads(response.choices[0].message.content)
        return MetaReflectionOutput(**output_dict)
