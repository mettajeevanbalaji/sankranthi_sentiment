"""LangChain pipeline: prompt | model | parser, plus retries."""
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.runnables import Runnable

from config import get_api_key, get_model_name
from models import StateReport
from prompts import build_prompt


def build_llm() -> BaseChatModel:
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=get_model_name(), google_api_key=get_api_key(), temperature=0.2, timeout=60,
    )


def build_chain(llm: BaseChatModel, retries: int = 2) -> Runnable:
    parser = PydanticOutputParser(pydantic_object=StateReport)
    prompt = build_prompt().partial(format_instructions=parser.get_format_instructions())
    # Retry covers both transient API errors and unparsable output.
    return (prompt | llm | parser).with_retry(stop_after_attempt=retries + 1)
