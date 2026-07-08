"""Azure OpenAI client factories (chat model + embeddings)."""
from functools import lru_cache

from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings

import config


@lru_cache(maxsize=1)
def get_chat_llm() -> AzureChatOpenAI:
    return AzureChatOpenAI(
        azure_endpoint=config.AZURE_OPENAI_ENDPOINT,
        api_key=config.AZURE_OPENAI_API_KEY,
        api_version=config.AZURE_OPENAI_API_VERSION,
        azure_deployment=config.AZURE_OPENAI_CHAT_DEPLOYMENT,
        timeout=120,
        max_retries=2,
    )


@lru_cache(maxsize=1)
def get_embeddings() -> AzureOpenAIEmbeddings:
    return AzureOpenAIEmbeddings(
        azure_endpoint=config.AZURE_OPENAI_ENDPOINT,
        api_key=config.AZURE_OPENAI_API_KEY,
        api_version=config.AZURE_OPENAI_API_VERSION,
        azure_deployment=config.AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
    )
