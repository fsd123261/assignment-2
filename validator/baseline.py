import base64
import io
import warnings

from openai import BadRequestError
from PIL import Image, UnidentifiedImageError

from validator.model import complete, detokenize, tokenize
from validator.prediction import Error, ErrorFamily
from validator.runner import Run


CONTEXT_FRACTION = 0.5  # 文本最多占模型上下文的一半
MAX_OUTPUT_TOKENS = 250  #模型回答最多 250 token
OMISSION = "\n[... omitted to fit model context ...]\n" # 中间被省略的占位符
COMPACTION_NOTE = "\nSome evidence may be omitted. Do not treat omissions as agent errors.\n"
#: Shrink the image's longest side by this factor each time text compaction alone
#: still overflows. The server's tokenizer does not count image tokens, so we let
#: its context errors drive downscaling instead of estimating a pixel budget.
IMAGE_DOWNSCALE_FACTOR = 0.7 # 图片每次缩小到 70%
#: Stop shrinking once the longest side reaches this floor; below it the figure is
#: unreadable and further retries cannot help, so we surface the overflow instead.
MIN_IMAGE_LONG_SIDE = 64 # 最长边缩到 64px 就停止（再缩就看不清了）


def _excerpt(text: str, tokens: list[int], limit: int) -> str:
    """Retain the beginning and end, including the run's final actions.
    截断，保留开头和结尾，包括该轮的最后几个动作"""
    if len(tokens) <= limit:
        return text
    head = limit // 2
    tail = limit - head
    return (
        (detokenize(tokens[:head]) if head else "")
        + OMISSION
        + (detokenize(tokens[-tail:]) if tail else "")
    )


def _compact(trajectory: str, inputs: str, fixed_prompt: str) -> tuple[str, str]:
    trajectory_info = tokenize(trajectory)
    context = trajectory_info.get("max_model_len")
    if type(context) is not int or context <= 0:
        raise RuntimeError("Validator server did not report a valid max_model_len")
    trajectory_tokens = trajectory_info["tokens"]
    input_tokens = tokenize(inputs)["tokens"]
    # Reserve half the context for the image, chat template, and tokenization
    # boundary differences. Count fixed text and omission markers separately.
    # 将上下文的一半保留给图片、聊天模板和分词边界差异。分别统计固定文本和省略标记。
    fixed_tokens = tokenize(fixed_prompt + COMPACTION_NOTE + OMISSION * 2)["tokens"]
    budget = int(context * CONTEXT_FRACTION) - len(fixed_tokens) - MAX_OUTPUT_TOKENS
    if budget < 0:
        raise RuntimeError("Task instructions exceed the baseline's context budget")
    total = len(trajectory_tokens) + len(input_tokens)
    trajectory_budget = budget * len(trajectory_tokens) // max(total, 1)
    return (
        _excerpt(trajectory, trajectory_tokens, trajectory_budget),
        _excerpt(inputs, input_tokens, budget - trajectory_budget),
    )


def _downscale(data: bytes) -> bytes | None:
    """Shrink a PNG's longest side by IMAGE_DOWNSCALE_FACTOR.

    Returns the smaller PNG, or None when the image cannot be shrunk further
    (already at the floor) or cannot be decoded at all.
    将 PNG 图像的最长边按 IMAGE_DOWNSCALE_FACTOR 缩小。
    返回缩小后的 PNG 图像；若图像无法进一步缩小（已达到下限）或完全无法解码，则返回 None。
    """
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            width, height = image.size
            mode = image.mode
    except (UnidentifiedImageError, OSError, ValueError):
        return None
    longest = max(width, height)
    if longest <= MIN_IMAGE_LONG_SIDE:
        return None
    scale = max(MIN_IMAGE_LONG_SIDE / longest, IMAGE_DOWNSCALE_FACTOR)
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    if new_size == (width, height):
        return None
    with Image.open(io.BytesIO(data)) as image:
        if mode not in ("RGB", "RGBA", "L"):
            image = image.convert("RGB")
        resized = image.resize(new_size, Image.LANCZOS)
    buffer = io.BytesIO()
    resized.save(buffer, format="PNG")
    return buffer.getvalue()


def _context_overflow(error: BadRequestError) -> bool:
    """在错误消息里找特征短语判断是不是上下文溢出。"""
    message = str(error).lower()
    return any(phrase in message for phrase in (
        "context_length_exceeded",
        "maximum context length",
        "maximum model length",
        "maximum input length",
    ))


def _ask(run: Run, family: ErrorFamily, question: str) -> list[Error]:
    inputs = "\n".join(
        f"{name}:\n{path.read_text(errors='replace')}" for name, path in run.inputs.items()
    )
    trajectory = str(run.messages)
    image_bytes = run.figure.read_bytes() if run.figure else None
    #把输入文件全部读成文本、轨迹转成字符串、图表读成字节

    def make_prompt(shown_trajectory: str, shown_inputs: str) -> str:
        return f"""{question}
Answer YES or NO, then explain briefly.

Task: {run.instructions}
Trajectory: {shown_trajectory}
Input files: {shown_inputs or '(none)'}
"""

    def ask(prompt: str, image: bytes | None) -> dict:
        content = [{"type": "text", "text": prompt}]
        if image is not None:
            encoded = base64.b64encode(image).decode()
            content.append(
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}}
            )
        return complete([{"role": "user", "content": content}], max_tokens=MAX_OUTPUT_TOKENS)

    try:
        response = ask(make_prompt(trajectory, inputs), image_bytes)
    except BadRequestError as error:
        if not _context_overflow(error):
            raise
        warnings.warn(
            f"Run {run.run_id} ({family.value}): model context exceeded; "
            f"retrying with text capped at {CONTEXT_FRACTION:.0%} of server context.",
            stacklevel=2,
        )
        shown_trajectory, shown_inputs = _compact(trajectory, inputs, make_prompt("", ""))
        prompt = make_prompt(shown_trajectory, shown_inputs) + COMPACTION_NOTE
        # Compacted text still overflows only when the image dominates the context.
        # Downscale it in place, retrying until the server accepts it or the figure
        # reaches a floor below which it would be unreadable anyway.
        image = image_bytes
        while True:
            try:
                response = ask(prompt, image)
                break
            except BadRequestError as retry_error:
                if not _context_overflow(retry_error):
                    raise
                smaller = _downscale(image) if image is not None else None
                if smaller is None:
                    raise
                with Image.open(io.BytesIO(smaller)) as shrunk:
                    new_size = shrunk.size
                warnings.warn(
                    f"Run {run.run_id} ({family.value}): still over context; "
                    f"downscaling figure to {new_size[0]}x{new_size[1]} and retrying.",
                    stacklevel=2,
                )
                image = smaller
    answer = response["choices"][0]["message"]["content"].strip()
    if not answer.upper().startswith("YES"):
        return []
    return [Error(family=family, evidence=answer[3:].lstrip(" :.-\n") or answer)]


def judge_execution(run: Run) -> list[Error]:
    return _ask(
        run,
        ErrorFamily.EXECUTION_FAILURE,
        "Did the agent crash, exhaust its turns, or give up without producing a valid figure?",
    )


def judge_data_and_chart(run: Run) -> list[Error]:
    wrong_data = _ask(
        run,
        ErrorFamily.WRONG_DATA,
        "Does the plotted data differ from what was requested in any way?",
    )
    wrong_chart = _ask(
        run,
        ErrorFamily.WRONG_CHART,
        "Does the figure fail to follow any part of the requested chart design?",
    )
    return wrong_data + wrong_chart


def judge_readability(run: Run) -> list[Error]:
    return _ask(
        run,
        ErrorFamily.HARD_TO_READ,
        "Is the rendered figure difficult or impossible to read?",
    )


def validate(run: Run) -> list[Error]:
    execution = judge_execution(run)
    if execution:
        return execution
    return judge_data_and_chart(run) + judge_readability(run)
