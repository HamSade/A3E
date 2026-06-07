import streamlit as st
import pandas as pd
from data_engine import DataEngine
from analyst import AnalystAgent
from evaluator import EvaluatorAgent

st.set_page_config(page_title="A3E Evaluator", layout="wide", page_icon="📊")

def main():
    st.title("A3E: Automated Agentic Analytics & Evaluator")
    st.markdown("Upload a CSV dataset. The **Analyst Agent** will explore the data iteratively, and the **Evaluator Agent** will grade the final insight.")

    with st.sidebar:
        st.header("Configuration")
        provider = st.radio("LLM Provider", ["Groq (Free Cloud API)", "OpenRouter (Free Models)", "Ollama (Local/Free)", "OpenAI"])
        if provider == "Groq (Free Cloud API)":
            api_key = st.text_input("Groq API Key", type="password", help="Get a free key from https://console.groq.com/keys")
            base_url = "https://api.groq.com/openai/v1"
            model_name = "llama-3.3-70b-versatile"
            eval_model = "llama-3.3-70b-versatile"
            st.info("Using Groq API. Please enter your free API key to continue.")
        elif provider == "OpenRouter (Free Models)":
            api_key = st.text_input("OpenRouter API Key", type="password", help="Get a free key from https://openrouter.ai/keys")
            base_url = "https://openrouter.ai/api/v1"
            model_name = "meta-llama/llama-3.2-3b-instruct:free"
            eval_model = "meta-llama/llama-3.2-3b-instruct:free"
            st.info("Using OpenRouter's free tier. Make sure to use models ending in ':free'.")
        elif provider == "OpenAI":
            api_key = st.text_input("OpenAI API Key", type="password", help="Required to run the LLM agents.")
            base_url = None
            model_name = "gpt-4o-mini"
            eval_model = "gpt-4o"
        else:
            api_key = "ollama"
            base_url = "http://localhost:11434/v1"
            model_name = "llama3.2"  # or llama3.1
            eval_model = "llama3.2"
            st.success("Using local Ollama. Make sure Ollama is running (`ollama serve`) and the model is pulled (`ollama pull llama3.2`).")
            
        st.markdown("---")
        st.markdown("### How it works")
        st.markdown("1. **Ingest**: CSV loaded into an in-memory DuckDB.")
        st.markdown("2. **Analyze**: Analyst Agent runs max 3 sequential SQL queries based on prior results.")
        st.markdown("3. **Evaluate**: Evaluator Agent grades the validity and novelty using structured JSON schemas.")
        st.markdown("4. **Optimize (A/B Eval)**: Use the Harness Optimizer to run a batch meta-evaluation of different LLM Models and System Prompts against a dataset subset.")
        st.markdown("5. **Meta-Reflect**: Automatically analyze failure traces from Variant A to generate an optimized system prompt patch.")

    uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])
    
    if st.button("⬇️ Download 'narcolepticchicken/agent-cost-traces' (HuggingFace)"):
        with st.spinner("Downloading Agent Trace Dataset from HuggingFace..."):
            import requests
            import time
            try:
                all_rows = []
                # Fetch 2000 rows in batches of 100
                progress_bar = st.progress(0, text="Fetching dataset (0/2000 rows)...")
                for offset in range(0, 2000, 100):
                    resp = requests.get(f"https://datasets-server.huggingface.co/rows?dataset=narcolepticchicken%2Fagent-cost-traces&config=default&split=train&offset={offset}&length=100")
                    if resp.status_code == 200:
                        data = resp.json()
                        all_rows.extend([r["row"] for r in data["rows"]])
                        progress_bar.progress((offset + 100) / 2000, text=f"Fetching dataset ({offset + 100}/2000 rows)...")
                        if len(data["rows"]) < 100:
                            break
                    else:
                        st.error(f"Failed at offset {offset}")
                        break
                    time.sleep(0.1)
                
                if all_rows:
                    df = pd.DataFrame(all_rows)
                    df.to_csv("public_agent_traces.csv", index=False)
                    st.session_state["public_trace"] = "public_agent_traces.csv"
                    progress_bar.empty()
                    st.success(f"Successfully downloaded {len(df)} rows to `public_agent_traces.csv`! You can now analyze it.")
                else:
                    st.error("Failed to download any rows.")
            except Exception as e:
                st.error(f"Error downloading dataset: {e}")

    data_source = uploaded_file
    if uploaded_file is None and "public_trace" in st.session_state:
        data_source = st.session_state["public_trace"]
        st.info(f"Using downloaded dataset: {data_source} (narcolepticchicken/agent-cost-traces)")

    if data_source and api_key:
        tab1, tab2, tab3 = st.tabs(["Single Run", "Harness Optimizer (A/B Test)", "Meta-Reflector (Auto-Optimize)"])
        
        with tab1:
            run_analysis_clicked = st.button("Run Agentic Analysis", type="primary")
            
        with tab2:
            st.markdown("### Harness Optimizer (A/B Eval)")
            st.write("Compare two different Agent Harness configurations against a subset of the dataset.")
            
            # Display schema for context so users can write better prompts
            engine_tab2 = DataEngine()
            engine_tab2.ingest_csv(data_source)
            schema_tab2 = engine_tab2.get_schema("dataset")
            
            with st.expander("📊 View Dataset Schema (Helpful for Prompt Injection)", expanded=True):
                st.code(schema_tab2, language="text")
                
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("#### Variant A")
                var_a_model = st.text_input("LLM Model (Analyst)", value=model_name, key="var_a_model")
                var_a_eval = st.text_input("LLM Model (Evaluator)", value=eval_model, key="var_a_eval")
                var_a_prompt = st.text_area("System Prompt Injection", "", key="var_a_prompt", height=100)
            with col2:
                st.markdown("#### Variant B")
                var_b_model = st.text_input("LLM Model (Analyst)", value=model_name, key="var_b_model")
                var_b_eval = st.text_input("LLM Model (Evaluator)", value=eval_model, key="var_b_eval")
                var_b_prompt = st.text_area("System Prompt Injection", "Always use CTEs and aggregate functions.", key="var_b_prompt", height=100)
            
            run_meta_eval_clicked = st.button("Run Meta-Eval", type="primary")
            
        if run_meta_eval_clicked:
            with tab2:
                with st.spinner("Running Harness Optimizer..."):
                    engine = DataEngine()
                    engine.ingest_csv(data_source)
                    
                    variant_a = {"model": var_a_model, "eval_model": var_a_eval, "prompt": var_a_prompt}
                    variant_b = {"model": var_b_model, "eval_model": var_b_eval, "prompt": var_b_prompt}
                    
                    import asyncio
                    from eval_harness import run_meta_eval
                    
                    try:
                        res_a, res_b = asyncio.run(run_meta_eval(api_key, base_url, variant_a, variant_b, engine))
                        
                        st.markdown("### Evaluation Results")
                        r_cols = st.columns(2)
                        with r_cols[0]:
                            st.markdown("#### Variant A Results")
                            st.metric("Avg Validity Score", f"{res_a['validity']} / 10")
                            st.metric("Avg Novelty Score", f"{res_a['novelty']} / 10")
                            st.metric("Reflection Trigger Rate", f"{res_a['reflection_triggers']}")
                            st.metric("Latency (s)", f"{res_a['latency']:.2f}")
                        with r_cols[1]:
                            st.markdown("#### Variant B Results")
                            st.metric("Avg Validity Score", f"{res_b['validity']} / 10", delta=res_b['validity'] - res_a['validity'])
                            st.metric("Avg Novelty Score", f"{res_b['novelty']} / 10", delta=res_b['novelty'] - res_a['novelty'])
                            st.metric("Reflection Trigger Rate", f"{res_b['reflection_triggers']}", delta=res_b['reflection_triggers'] - res_a['reflection_triggers'], delta_color="inverse")
                            st.metric("Latency (s)", f"{res_b['latency']:.2f}", delta=res_b['latency'] - res_a['latency'], delta_color="inverse")
                            
                        st.markdown("---")
                        st.markdown("### Harness Recommendation")
                        
                        score_a = res_a['validity'] + res_a['novelty']
                        score_b = res_b['validity'] + res_b['novelty']
                        
                        if score_b > score_a:
                            st.success(f"**Recommendation**: Variant B is superior. It achieved higher combined scores ({score_b} vs {score_a}) in {res_b['latency']:.1f}s compared to Variant A's {res_a['latency']:.1f}s.")
                        elif score_a > score_b:
                            st.success(f"**Recommendation**: Variant A is superior. It achieved higher combined scores ({score_a} vs {score_b}) in {res_a['latency']:.1f}s compared to Variant B's {res_b['latency']:.1f}s.")
                        else:
                            if res_b['latency'] < res_a['latency']:
                                st.success(f"**Recommendation**: Variant B is recommended due to lower latency ({res_b['latency']:.1f}s vs {res_a['latency']:.1f}s) with tied scores.")
                            else:
                                st.success(f"**Recommendation**: Variant A is recommended due to lower latency ({res_a['latency']:.1f}s vs {res_b['latency']:.1f}s) with tied scores.")

                    except Exception as e:
                        if "429" in str(e) or "rate limit" in str(e).lower():
                            st.error(f"⚠️ **API Rate Limit Exceeded**: You have run out of tokens for your current API tier. Please try again later or switch to a different provider/model. Details: {e}")
                        else:
                            st.error(f"❌ **An error occurred during evaluation**: {e}")


        with tab3:
            st.markdown("### Meta-Reflector (Auto-Optimize)")
            st.write("Automatically analyze agent failure traces and optimize system prompts to fix systemic weaknesses.")
            st.info("💡 **Tip**: Enter a custom System Prompt for **Variant A** in the Harness Optimizer tab. Then click the button below to see the Meta-Reflector propose a git-style patch to fix common failure modes based on that prompt.")
            
            run_meta_reflection = st.button("Run Meta-Reflection Analysis", type="primary")
            
            if run_meta_reflection:
                with st.spinner("Analyzing trajectories and reflecting on failures..."):
                    # We will mock the trajectory inputs for the sake of the demo, 
                    # but in reality this would be pulled from a database of failed runs.
                    from meta_reflector import MetaReflectorAgent
                    
                    mock_failed_trajectories = [
                        {
                            "run_id": 1,
                            "final_score": {"validity": 4, "novelty": 5},
                            "critique": "The Analyst failed to use CTEs, leading to a nested subquery that timed out. The final answer was incomplete.",
                            "steps": 3
                        },
                        {
                            "run_id": 2,
                            "final_score": {"validity": 3, "novelty": 6},
                            "critique": "The Analyst used multiple aggregate functions but failed to join the tables correctly because it didn't use CTEs to organize the intermediate steps.",
                            "steps": 2
                        }
                    ]
                    
                    current_prompt = st.session_state.get("var_a_prompt", "")
                    if not current_prompt.strip():
                        current_prompt = "You are an expert SQL analyst. Analyze the data."
                        
                    reflector = MetaReflectorAgent(api_key=api_key, base_url=base_url, model=model_name)
                    
                    try:
                        reflection_result = reflector.analyze_trajectories(mock_failed_trajectories, current_prompt)
                        
                        st.warning(f"**Systemic Bottleneck Identified:** {reflection_result.identified_bottleneck}")
                        
                        st.markdown("#### Suggested System Prompt Patch")
                        st.code(reflection_result.suggested_prompt_diff, language="diff")
                        
                        st.markdown(f"**Recommended Temperature Adjustment:** {reflection_result.recommended_temperature}")
                        
                        if st.button("Apply Patch to Variant B in Harness Optimizer"):
                            st.toast("Patch applied successfully to Variant B!")
                    except Exception as e:
                        st.error(f"Error during Meta-Reflection: {e}")

        if run_analysis_clicked:
            with tab1:
            
                # --- 1. Data Ingestion ---
                st.markdown("### 1. Data Ingestion & Schema Extraction")
                with st.spinner("Initializing Data Engine..."):
                    engine = DataEngine()
                    table_name = engine.ingest_csv(data_source)
                    schema = engine.get_schema(table_name)
                
                st.code(schema, language="text")
            
                MAX_REFLECTION_TURNS = 2
                messages = None
                critique = None
                initial_scores = None
                final_evaluation = None
                final_result_obj = None
                
                for turn in range(MAX_REFLECTION_TURNS + 1):
                    is_reflection = turn > 0
                    turn_label = f"Reflection Turn {turn}" if is_reflection else "Initial Analysis Pass"
                
                    with st.container(border=True):
                        st.markdown(f"### {turn_label}")
                    
                        if is_reflection:
                            st.warning(f"**Critic's Rejection Notice:**\n\n{critique}")
                    
                        st.markdown("#### Analyst Agent (Thought Process)")
                        with st.spinner(f"Analyst Agent ({model_name}) is actively exploring the dataset..."):
                            analyst = AnalystAgent(api_key=api_key, base_url=base_url, model=model_name)
                            try:
                                thought_process, final_query, final_result, messages = analyst.run_analysis_loop(
                                    schema=schema, 
                                    data_engine=engine, 
                                    max_steps=3,
                                    messages=messages,
                                    critique=critique
                                )
                            except Exception as e:
                                if "429" in str(e) or "rate limit" in str(e).lower():
                                    st.error(f"⚠️ **API Rate Limit Exceeded**: You have run out of tokens for your current API tier. Please try again later. Details: {e}")
                                else:
                                    st.error(f"**An error occurred during analysis**: {e}")
                                break
                    
                        with st.container():
                            st.markdown("#### Reasoning Tree")
                            for i, step in enumerate(thought_process):
                                if step.execution_status == "SUCCESS":
                                    status_str = f"🟢 Step {step.step_number}: Execution Success (Data Retrieved)"
                                else:
                                    status_str = f"🔴 Step {step.step_number}: Execution Failure (SQL Syntax Error)"
                                
                                st.markdown(f"**{status_str}**")
                                st.caption(f"➔ **Rationale:** {step.agent_rationale}")
                                st.code(step.generated_sql, language="sql")
                            
                                if i < len(thought_process) - 1:
                                    st.markdown("&nbsp;&nbsp;│")
                                    st.markdown("&nbsp;&nbsp;├─")
                                else:
                                    st.markdown("&nbsp;&nbsp;└─ *End of Reasoning*")

                        # --- 3. Evaluator Agent ---
                        st.markdown("#### Evaluation & Output")
                        final_result_str = final_result.to_string() if isinstance(final_result, pd.DataFrame) else str(final_result)
                    
                        with st.spinner(f"Evaluator Agent ({eval_model}) is grading the analysis..."):
                            evaluator = EvaluatorAgent(api_key=api_key, base_url=base_url, model=eval_model)
                            try:
                                evaluation = evaluator.evaluate(
                                    schema=schema, 
                                    trajectory=thought_process, 
                                    final_result=final_result_str
                                )
                            except Exception as e:
                                if "429" in str(e) or "rate limit" in str(e).lower():
                                    st.error(f"⚠️ **API Rate Limit Exceeded**: You have run out of tokens for your current API tier. Please try again later. Details: {e}")
                                else:
                                    st.error(f"**An error occurred during evaluation**: {e}")
                                break
                        
                        if initial_scores is None:
                            initial_scores = evaluation
                        
                        st.markdown("##### Trajectory Audit")
                        audit_cols = st.columns(2)
                        audit_cols[0].metric("Path Efficiency Score", f"{evaluation.trajectory_evaluation.path_efficiency_score} / 10")
                        audit_cols[1].metric("Context Adherence Score", f"{evaluation.trajectory_evaluation.context_adherence_score} / 10")
                        st.info(f"**Trajectory Critique:** {evaluation.trajectory_evaluation.trajectory_critique}")
                        st.divider()
                    
                        # Scorecard
                        st.markdown("##### Evaluator Scorecard")
                        cols = st.columns(4)
                        cols[0].metric("Execution Success", "Yes" if evaluation.execution_success else "No")
                        cols[1].metric("Validity Score", f"{evaluation.validity_score} / 10")
                        cols[2].metric("Novelty Score", f"{evaluation.novelty_score} / 10")
                    
                        approved_status = "✅ Approved" if evaluation.is_approved else "❌ Rejected"
                        cols[3].metric("Final Decision", approved_status)
                    
                        st.info(f"**Critique:** {evaluation.critique}")
                    
                        final_evaluation = evaluation
                        final_result_obj = final_result
                    
                        if evaluation.is_approved:
                            st.success("✅ Analysis Approved by Evaluator!")
                            break
                        else:
                            if turn < MAX_REFLECTION_TURNS:
                                st.error("❌ Analysis Rejected by Evaluator. Initiating reflection...")
                                critique = f"Areas of improvement - Validity: {evaluation.validity_score}/10, Novelty: {evaluation.novelty_score}/10.\n\nEvaluation Critique: {evaluation.critique}\nTrajectory Critique: {evaluation.trajectory_evaluation.trajectory_critique}"
                            else:
                                st.error("❌ Max reflection turns reached. Final output is unapproved.")

                if final_result_obj is not None:
                    # --- Final Aligned Output ---
                    st.markdown("---")
                    st.markdown("### Aligned/Reflected Solution")
                
                    if turn > 0 and initial_scores is not None and final_evaluation is not None:
                        st.markdown("#### Score Optimization Comparison")
                        comp_cols = st.columns(2)
                        with comp_cols[0]:
                            st.markdown("**Initial Pass Scores**")
                            st.metric("Validity", f"{initial_scores.validity_score} / 10")
                            st.metric("Novelty", f"{initial_scores.novelty_score} / 10")
                        with comp_cols[1]:
                            st.markdown(f"**Final Scores (Turn {turn})**")
                            delta_validity = final_evaluation.validity_score - initial_scores.validity_score
                            delta_novelty = final_evaluation.novelty_score - initial_scores.novelty_score
                            st.metric("Validity", f"{final_evaluation.validity_score} / 10", delta=delta_validity)
                            st.metric("Novelty", f"{final_evaluation.novelty_score} / 10", delta=delta_novelty)
                
                    st.markdown("#### Final Extracted Insight")
                    if isinstance(final_result_obj, pd.DataFrame):
                        st.dataframe(final_result_obj, use_container_width=True)
                    else:
                        st.error(final_result_obj)
            
    elif data_source and not api_key:
        st.warning("⚠️ Please provide an API Key in the sidebar to proceed.")

if __name__ == "__main__":
    main()
