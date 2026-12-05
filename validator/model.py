"""The judge model, reached through an OpenAI-compatible endpoint.

`complete` takes chat messages and returns the whole response, so a question can
be one turn or several, with or without a figure attached. ASSIGNMENT.md shows
how to put an image in a message.
"""

import os
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

#: Stable alias exposed by the canonical student/staff validator deployment.
MODEL = os.getenv("VALIDATOR_MODEL", "validator")

#: When set to a positive integer, emulate the assignment's vLLM context limit
#: with a local tokenizer instead of calling the server's /tokenize routes.
#: Hosted APIs (e.g. Bailian) do not expose vLLM tokenizer endpoints, but the
#: baseline's compaction logic needs max_model_len plus reversible token chunks.
_CONTEXT_LEN = int(os.getenv("VALIDATOR_CONTEXT_LEN", "0") or "0")
_CHARS_PER_TOKEN = 4


def _client() -> OpenAI:
    base_url = os.getenv("VALIDATOR_BASE_URL")
    api_key = os.getenv("VALIDATOR_API_KEY")
    missing = [
        name
        for name, value in {
            "VALIDATOR_BASE_URL": base_url,
            "VALIDATOR_API_KEY": api_key,
        }.items()
        if not value
    ]
    if missing:
        raise RuntimeError(
            f"missing {', '.join(missing)}; copy .env.example to .env and fill in your deployment"
        )
    return OpenAI(base_url=base_url, api_key=api_key, timeout=300, max_retries=3)


def complete(messages: list[dict[str, Any]], **generation: Any) -> dict[str, Any]: #**收集多余的关键字参数,调用时传的所有额外关键字参数都会被打包成字典 generation.
    options = {"temperature": 0, **generation} #把 generation 的键值对展开合并这个新字典
    response = _client().chat.completions.create(
        model=MODEL,
        messages=messages,  # type: ignore[arg-type] - kept flexible for image parts
        **options,#把字典展开成一个个关键字参数传入
    )
    return response.model_dump() 


def _tokenizer_request(endpoint: str, **body: Any) -> dict[str, Any]:
    # vLLM's tokenizer routes live beside /v1, not inside it. Keep any proxy
    # path prefix and use the same authenticated client as chat completions.
    client = _client()
    root = str(client.base_url).rstrip("/").removesuffix("/v1")
    return client.post(
        f"{root}/{endpoint}", cast_to=dict[str, Any], body={"model": MODEL, **body}
    )


def tokenize(text: str) -> dict[str, Any]:
    """Return token chunks and max_model_len.

    With VALIDATOR_CONTEXT_LEN set, use a local 4-characters-per-token
    approximation so hosted APIs without vLLM tokenizer routes still exercise
    the baseline's 50%-of-context compaction. Otherwise ask the vLLM server.
    返回令牌片段和 max_model_len。

    如果设置了 VALIDATOR_CONTEXT_LEN，则使用每令牌 4 个字符的本地近似值，
    以便未配置 vLLM 令牌化器的托管 API 仍能执行基线中“上下文的 50%”的压缩操作。
    否则，向 vLLM 服务器请求
    """
    if _CONTEXT_LEN > 0:
        chunks = [text[i : i + _CHARS_PER_TOKEN] for i in range(0, len(text), _CHARS_PER_TOKEN)]
        return {"tokens": chunks, "max_model_len": _CONTEXT_LEN}
    return _tokenizer_request("tokenize", prompt=text, add_special_tokens=False)


def detokenize(tokens: list[Any]) -> str:
    """Inverse of tokenize for whichever backend produced the chunks."""
    if _CONTEXT_LEN > 0:
        return "".join(tokens)
    return _tokenizer_request("detokenize", tokens=tokens)["prompt"]
