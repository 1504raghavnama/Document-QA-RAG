"""Evaluation dataset format (JSON).

{
  "name": "...",
  "questions": [
    {"id": "q1", "question": "...", "must_include": ["24"],
     "relevant": [{"document_name": "handbook.md", "page_number": 1}]},
    {"id": "q2", "question": "...", "answerable": false}
  ]
}
"""

import json
from pathlib import Path

from pydantic import BaseModel, Field, model_validator


class RelevantSource(BaseModel):
    document_name: str
    page_number: int | None = None  # None = any page of the document counts


class EvalQuestion(BaseModel):
    id: str
    question: str
    answerable: bool = True
    # Key facts the answer must mention (case-insensitive substring match)
    must_include: list[str] = Field(default_factory=list)
    relevant: list[RelevantSource] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_consistency(self) -> "EvalQuestion":
        if self.answerable and not self.relevant:
            raise ValueError(f"Question {self.id}: answerable questions need at least one 'relevant' source.")
        if not self.answerable and (self.relevant or self.must_include):
            raise ValueError(f"Question {self.id}: unanswerable questions can't have 'relevant' or 'must_include'.")
        return self


class EvalDataset(BaseModel):
    name: str
    description: str = ""
    questions: list[EvalQuestion]

    @model_validator(mode="after")
    def _unique_ids(self) -> "EvalDataset":
        ids = [q.id for q in self.questions]
        if len(ids) != len(set(ids)):
            raise ValueError("Question ids must be unique.")
        return self


def load_dataset(path: str | Path) -> EvalDataset:
    return EvalDataset.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))
