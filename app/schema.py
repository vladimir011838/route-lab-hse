"""Одна схема для оценки и FastAPI. Ошибки не отражают исходный текст."""
import unicodedata

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Ticket(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    text: str = Field(min_length=1, max_length=500)

    @field_validator("text")
    @classmethod
    def clean(cls, text: str) -> str:
        if any(unicodedata.category(c).startswith("C") for c in text):
            raise ValueError("Недопустимый управляющий символ")
        if not any("а" <= c <= "я" or c == "ё" for c in text.lower()):
            raise ValueError("Нужны русские буквы")
        return " ".join(text.split())


class Prediction(BaseModel):
    label: str
    score: float
    version: str
    run_id: str
    request_id: str
    inference_ms: float
