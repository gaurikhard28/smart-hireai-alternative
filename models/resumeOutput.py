from pydantic import BaseModel
from typing import List

class ResumeOutput(BaseModel):
    score: int
    improvements: List[str]
    warnings: List[str]


