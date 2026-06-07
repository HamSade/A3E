import duckdb
import pandas as pd
from typing import Tuple, Dict, Any, Union

class DataEngine:
    def __init__(self):
        """Initializes an in-memory DuckDB instance."""
        self.con = duckdb.connect(database=':memory:')
        
    def ingest_csv(self, file_path_or_buffer) -> str:
        """
        Ingests a CSV into an in-memory DuckDB instance and returns the table name.
        Uses Pandas under the hood to comfortably handle Streamlit's UploadedFile buffers.
        """
        table_name = "dataset"
        # Reset buffer pointer if it's an uploaded file/BytesIO to allow multiple reads
        if hasattr(file_path_or_buffer, 'seek'):
            file_path_or_buffer.seek(0)
            
        # Reading via pandas to easily support BytesIO from Streamlit
        df = pd.read_csv(file_path_or_buffer)
        self.con.register(table_name, df)
        return table_name
        
    def get_schema(self, table_name: str) -> str:
        """
        Extracts the schema (column names, types, and top 3 sample rows) to inject 
        into the Agent prompts.
        """
        # Describe the schema
        schema_df = self.con.execute(f"DESCRIBE {table_name}").df()
        columns_info = schema_df[['column_name', 'column_type']].to_dict(orient='records')
        
        # Get top 3 samples
        sample_df = self.con.execute(f"SELECT * FROM {table_name} LIMIT 3").df()
        
        schema_str = "Columns:\n"
        for col in columns_info:
            schema_str += f"- {col['column_name']} ({col['column_type']})\n"
            
        schema_str += "\nSample Data (Top 3 rows):\n"
        schema_str += sample_df.to_string(index=False)
        return schema_str
        
    def execute_query(self, query: str) -> Union[pd.DataFrame, str]:
        """
        Safely executes a query. 
        Returns either a Pandas DataFrame on success or a stringified SQL syntax error.
        """
        try:
            result = self.con.execute(query).df()
            return result
        except Exception as e:
            return f"Error executing query: {str(e)}"
