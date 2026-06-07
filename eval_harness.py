import time
import asyncio
import pandas as pd
from typing import Dict, Any, Tuple
from data_engine import DataEngine
from analyst import AnalystAgent
from evaluator import EvaluatorAgent

async def run_single_eval(
    api_key: str, 
    base_url: str, 
    model_name: str, 
    eval_model: str, 
    system_prompt_injection: str, 
    data_df: pd.DataFrame
) -> Dict[str, Any]:
    start_time = time.time()
    
    MAX_REFLECTION_TURNS = 2
    messages = None
    critique = None
    
    def sync_run():
        nonlocal messages, critique
        # Setup isolated data engine for this run inside the thread
        engine = DataEngine()
        engine.con.register("dataset", data_df)
        schema = engine.get_schema("dataset")
        
        # Prepare custom prompt if provided
        base_system_prompt = f"""You are an expert Data Analyst Agent.
Your objective is to generate SQL queries to discover non-trivial, interesting insights from the dataset.
You have access to an in-memory DuckDB database with the following schema:
{schema}

The table name is always 'dataset'. 
Provide a brief rationale for your query, then return the SQL query surrounded by ```sql and ``` markdown tags.
"""
        if system_prompt_injection:
            base_system_prompt += f"\nADDITIONAL INSTRUCTIONS:\n{system_prompt_injection}\n"
            
        messages = [
            {"role": "system", "content": base_system_prompt},
            {"role": "user", "content": "Write a SQL query to explore the data and find a meaningful insight."}
        ]

        analyst = AnalystAgent(api_key=api_key, base_url=base_url, model=model_name)
        evaluator = EvaluatorAgent(api_key=api_key, base_url=base_url, model=eval_model)
        
        reflection_triggers = 0
        final_validity = 0
        final_novelty = 0
        
        for turn in range(MAX_REFLECTION_TURNS + 1):
            if turn > 0:
                # Reset messages to save massive amounts of tokens
                messages = [
                    {"role": "system", "content": base_system_prompt},
                    {"role": "user", "content": "Write a SQL query to explore the data and find a meaningful insight."}
                ]
                
            thought_process, final_query, final_result, new_messages = analyst.run_analysis_loop(
                schema=schema, 
                data_engine=engine, 
                max_steps=3,
                messages=messages,
                critique=critique
            )
            messages = new_messages
            
            final_result_str = final_result.to_string() if isinstance(final_result, pd.DataFrame) else str(final_result)
            
            evaluation = evaluator.evaluate(
                schema=schema, 
                trajectory=thought_process, 
                final_result=final_result_str
            )
            
            final_validity = evaluation.validity_score
            final_novelty = evaluation.novelty_score
            
            if evaluation.is_approved:
                break
            else:
                if turn < MAX_REFLECTION_TURNS:
                    reflection_triggers += 1
                    critique = f"Areas of improvement - Validity: {evaluation.validity_score}/10, Novelty: {evaluation.novelty_score}/10.\n\nEvaluation Critique: {evaluation.critique}\nTrajectory Critique: {evaluation.trajectory_evaluation.trajectory_critique}"

        latency = time.time() - start_time
        return {
            "validity": final_validity,
            "novelty": final_novelty,
            "reflection_triggers": reflection_triggers,
            "latency": latency
        }
        
    return await asyncio.to_thread(sync_run)


async def run_meta_eval(
    api_key: str, base_url: str,
    variant_a: Dict[str, str], 
    variant_b: Dict[str, str], 
    data_engine: DataEngine
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    # Slice first 50 rows
    try:
        df_50 = data_engine.con.execute("SELECT * FROM dataset LIMIT 50").df()
    except Exception as e:
        df_50 = pd.DataFrame()
        
    # Run variants sequentially instead of concurrently to prevent hitting free-tier API rate limits (like Groq's 12k TPM)
    res_a = await run_single_eval(api_key, base_url, variant_a['model'], variant_a['eval_model'], variant_a['prompt'], df_50)
    res_b = await run_single_eval(api_key, base_url, variant_b['model'], variant_b['eval_model'], variant_b['prompt'], df_50)
    
    return res_a, res_b
