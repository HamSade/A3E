import openai
import pandas as pd
from typing import List, Dict, Any, Tuple, Union
import re
from models import ReasoningStep

class AnalystAgent:
    def __init__(self, api_key: str, base_url: str = None, model: str = "gpt-4o-mini"):
        """Initializes the Analyst Agent with the OpenAI client."""
        self.client = openai.OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        
    def _extract_sql(self, text: str) -> str:
        """Strictly parses the output to extract just the SQL string."""
        match = re.search(r'```sql\s*(.*?)\s*```', text, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()
        
        # Fallback if the model forgot markdown tags
        return text.strip()

    def run_analysis_loop(self, schema: str, data_engine, max_steps: int = 3, messages: List[Dict[str, Any]] = None, critique: str = None) -> Tuple[List[ReasoningStep], str, Union[pd.DataFrame, str], List[Dict[str, Any]]]:
        """
        Iteratively explores the data, executes queries, and informs its next step
        based on intermediate results to produce a coherent sequence of queries.
        Limits to a maximum of 3 sequential reasoning steps to prevent infinite loops.
        Supports reflection by accepting previous messages and a critique.
        """
        if messages is None:
            system_prompt = f"""You are an expert Data Analyst Agent.
Your objective is to generate SQL queries to discover non-trivial, interesting insights from the dataset.
You have access to an in-memory DuckDB database with the following schema:
{schema}

The table name is always 'dataset'. 
Provide a brief rationale for your query, then return the SQL query surrounded by ```sql and ``` markdown tags.
"""
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "Write a SQL query to explore the data and find a meaningful insight."}
            ]
        else:
            if critique:
                messages.append({
                    "role": "system", 
                    "content": f"CRITIQUE FROM EVALUATOR:\n{critique}\n\nYou must explicitly address this critique, modify your SQL exploration path, and generate a revised insight."
                })
        
        trajectory: List[ReasoningStep] = []
        final_result = None
        final_query = ""
        
        import time
        for step in range(max_steps):
            response = None
            retries = 3
            for attempt in range(retries):
                try:
                    response = self.client.chat.completions.create(
                        model=self.model,
                        messages=messages,
                        temperature=0.2  # Keep deterministic but allow slight creativity
                    )
                    break
                except Exception as e:
                    if "429" in str(e) or "rate limit" in str(e).lower():
                        if attempt < retries - 1:
                            time.sleep(30)
                            continue
                    raise e
            
            ai_message = response.choices[0].message.content
            sql_query = self._extract_sql(ai_message)
            
            # Extract rationale (everything that is not the SQL query block)
            agent_rationale = re.sub(r'```sql\s*.*?\s*```', '', ai_message, flags=re.DOTALL | re.IGNORECASE).strip()
            if not agent_rationale:
                agent_rationale = "No rationale provided."
            
            # Execute query in the Data Engine
            result = data_engine.execute_query(sql_query)
            
            is_error = isinstance(result, str) and result.startswith("Error")
            execution_status = "SQL_ERROR" if is_error else "SUCCESS"
            
            # Create execution output summary
            if isinstance(result, pd.DataFrame):
                exec_summary = result.to_string()
            else:
                exec_summary = str(result)
                
            step_record = ReasoningStep(
                step_number=step + 1,
                generated_sql=sql_query,
                execution_status=execution_status,
                execution_output_summary=exec_summary,
                agent_rationale=agent_rationale
            )
            trajectory.append(step_record)
            
            final_query = sql_query
            final_result = result
            
            if is_error:
                # Pass error back to the agent to fix, including the full trajectory
                history_text = "\n".join([
                    f"Step {s.step_number} | Rationale: {s.agent_rationale} | Query: {s.generated_sql} | Status: {s.execution_status} | Output: {s.execution_output_summary[:200]}"
                    for s in trajectory
                ])
                messages.append({"role": "assistant", "content": ai_message})
                messages.append({"role": "user", "content": f"Execution failed with error:\n{result}\n\nHere is your full reasoning trajectory so far:\n{history_text}\n\nPlease fix the syntax or logic error and try again. Provide your rationale, then return ONLY the new SQL query."})
            else:
                if step < max_steps - 1:
                    # Provide data to inform the next query
                    messages.append({"role": "assistant", "content": ai_message})
                    # Sample result to avoid blowing up context
                    result_preview = exec_summary[:500]
                    messages.append({
                        "role": "user", 
                        "content": f"Execution succeeded. Result preview:\n{result_preview}\nBased on this result, write a deeper or more sophisticated SQL query to find a stronger, non-trivial operational insight. If you already have a strong insight, write a query that cleanly summarizes it."
                    })
                else:
                    # Loop complete
                    break
                    
        return trajectory, final_query, final_result, messages
