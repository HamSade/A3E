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
        api_key = st.text_input("OpenAI API Key", type="password", help="Required to run the LLM agents.")
        st.markdown("---")
        st.markdown("### How it works")
        st.markdown("1. **Ingest**: CSV loaded into an in-memory DuckDB.")
        st.markdown("2. **Analyze**: Analyst Agent runs max 3 sequential SQL queries based on prior results.")
        st.markdown("3. **Evaluate**: Evaluator Agent grades the validity and novelty using structured JSON schemas.")

    uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])

    if uploaded_file and api_key:
        if st.button("Run Agentic Analysis", type="primary"):
            
            # --- 1. Data Ingestion ---
            st.markdown("### 1. Data Ingestion & Schema Extraction")
            with st.spinner("Initializing Data Engine..."):
                engine = DataEngine()
                table_name = engine.ingest_csv(uploaded_file)
                schema = engine.get_schema(table_name)
                
            st.code(schema, language="text")
            
            # --- 2. Analyst Agent ---
            st.markdown("### 2. Analyst Agent (Thought Process)")
            thought_process_container = st.container()
            
            with st.spinner("Analyst Agent is actively exploring the dataset..."):
                analyst = AnalystAgent(api_key=api_key)
                thought_process, final_query, final_result = analyst.run_analysis_loop(
                    schema=schema, 
                    data_engine=engine, 
                    max_steps=3
                )
            
            with thought_process_container.expander("View Execution Sequence", expanded=True):
                for step in thought_process:
                    st.markdown(f"**Step {step['step']} Query:**")
                    st.code(step['query'], language="sql")
                    st.markdown("**Intermediate Result:**")
                    
                    # Distinguish between error and standard text
                    if step['result'].startswith("Error"):
                        st.error(step['result'])
                    else:
                        st.text(step['result'][:1000] + ("..." if len(step['result']) > 1000 else ""))
                    st.divider()

            # --- 3. Evaluator Agent ---
            st.markdown("### 3. Evaluation & Output")
            final_result_str = final_result.to_string() if isinstance(final_result, pd.DataFrame) else str(final_result)
            
            with st.spinner("Evaluator Agent is grading the analysis..."):
                evaluator = EvaluatorAgent(api_key=api_key)
                evaluation = evaluator.evaluate(
                    schema=schema, 
                    query_sequence=thought_process, 
                    final_result=final_result_str
                )
                
            # Render Dashboard Card
            st.markdown("#### Final Insight Card")
            
            if isinstance(final_result, pd.DataFrame):
                st.dataframe(final_result, use_container_width=True)
            else:
                st.error(final_result)
            
            # Scorecard
            st.markdown("#### Evaluator Scorecard")
            cols = st.columns(4)
            cols[0].metric("Execution Success", "Yes" if evaluation.execution_success else "No")
            cols[1].metric("Validity Score", f"{evaluation.validity_score} / 10")
            cols[2].metric("Novelty Score", f"{evaluation.novelty_score} / 10")
            
            approved_status = "✅ Approved" if evaluation.is_approved else "❌ Rejected"
            cols[3].metric("Final Decision", approved_status)
            
            st.info(f"**Critique:** {evaluation.critique}")
            
    elif uploaded_file and not api_key:
        st.warning("⚠️ Please provide an OpenAI API Key in the sidebar to proceed.")

if __name__ == "__main__":
    main()
