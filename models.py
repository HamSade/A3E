from pydantic import BaseModel, Field

class ReasoningStep(BaseModel):
    step_number: int
    generated_sql: str
    execution_status: str
    execution_output_summary: str
    agent_rationale: str

class TrajectoryEvaluation(BaseModel):
    path_efficiency_score: int = Field(description="Did the agent fix errors logically or guess randomly? (int 1-10)")
    context_adherence_score: int = Field(description="Did the agent successfully exploit clues from previous steps? (int 1-10)")
    trajectory_critique: str = Field(description="2-sentence breakdown of the agent's logical progression.")

class MetaReflectionOutput(BaseModel):
    identified_bottleneck: str = Field(description="A 1-sentence summary of the systemic failure.")
    suggested_prompt_diff: str = Field(description="The exact recommended changes to the Analyst's system prompt, formatted strictly using standard Git diff syntax (lines starting with - for removals and + for additions).")
    recommended_temperature: float = Field(description="A suggested temperature adjustment to reduce variance if needed.")
