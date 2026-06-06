import openai
import pandas as pd
from typing import List, Dict, Any, Tuple, Union
import re

class AnalystAgent:
    def __init__(self, api_key: str, model: str = "gpt-4o-mini"):
        """Initializes the Analyst Agent with the OpenAI client."""
        self.client = openai.OpenAI(api_key=api_key)
        self.model = model
        
    def _extract_sql(self, text: str) -> str:
        """Strictly parses the output to extract just the SQL string."""
        match = re.search(r'```sql\s*(.*?)\s*```', text, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()
        
        # Fallback if the model forgot markdown tags
        return text.strip()

    def run_analysis_loop(self, schema: str, data_engine, max_steps: int = 3) -> Tuple[List[Dict[str, Any]], str, Union[pd.DataFrame, str]]:
        """
        Iteratively explores the data, executes queries, and informs its next step
        based on intermediate results to produce a coherent sequence of queries.
        Limits to a maximum of 3 sequential reasoning steps to prevent infinite loops.
        """
        system_prompt = f"""You are an expert Data Analyst Agent.
Your objective is to generate SQL queries to discover non-trivial, interesting insights from the dataset.
You have access to an in-memory DuckDB database with the following schema:
{schema}

The table name is always 'dataset'. 
Return ONLY the SQL query surrounded by ```sql and ``` markdown tags. Do not explain your query.
"""
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "Write a SQL query to explore the data and find a meaningful insight."}
        ]
        
        thought_process = []
        final_result = None
        final_query = ""
        
        for step in range(max_steps):
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.2  # Keep deterministic but allow slight creativity
            )
            
            ai_message = response.choices[0].message.content
            sql_query = self._extract_sql(ai_message)
            
            # Execute query in the Data Engine
            result = data_engine.execute_query(sql_query)
            
            step_record = {
                "step": step + 1,
                "query": sql_query,
                "result": result.to_string() if isinstance(result, pd.DataFrame) else str(result)
            }
            thought_process.append(step_record)
            final_query = sql_query
            final_result = result
            
            if isinstance(result, str) and result.startswith("Error"):
                # Pass error back to the agent to fix
                messages.append({"role": "assistant", "content": ai_message})
                messages.append({"role": "user", "content": f"Execution failed with error:\n{result}\nPlease fix the syntax or logic error and try again. Return ONLY the new SQL query."})
            else:
                if step < max_steps - 1:
                    # Provide data to inform the next query
                    messages.append({"role": "assistant", "content": ai_message})
                    # Sample result to avoid blowing up context
                    result_preview = step_record['result'][:2000]
                    messages.append({
                        "role": "user", 
                        "content": f"Execution succeeded. Result preview:\n{result_preview}\nBased on this result, write a deeper or more sophisticated SQL query to find a stronger, non-trivial operational insight. If you already have a strong insight, write a query that cleanly summarizes it."
                    })
                else:
                    # Loop complete
                    break
                    
        return thought_process, final_query, final_result
