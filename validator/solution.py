"""The validator you write. This is the only file you need to modify.

Each function evaluates a single run object and returns the errors it finds.
An empty list means that no errors were found. `validator/runner.py` defines
what a run object contains, and `ASSIGNMENT.md` defines the four error families you may report.
您编写的验证器。这是您唯一需要修改的文件。

每个函数都会评估一个运行对象，并返回其发现的错误。
空列表表示未发现任何错误。`validator/runner.py` 定义了运行对象包含的内容，
而 `ASSIGNMENT.md` 定义了您可以报告的四类错误。
"""

from validator.model import complete  # noqa: F401
from validator.prediction import Error, ErrorFamily  # noqa: F401
from validator.runner import Run
from PIL import Image
from validator.baseline import _ask 

WRONG_DATA_QUESTION = """Check ONLY whether the plotted DATA are the data requested.
Use the task, input files, trajectory and figure.

Answer YES only if you can name a concrete mismatch in one of:
 1. Wrong values: a number, position, aggregation, scaling, normalisation,
    sampled range/grid, or a value encoded by bubble size/colour/error bar.
 2. Missing data: a requested series, category, group, panel or data point is absent.
 3. Wrong selection: wrong column/filter/subset, or unrequested series included.
 4. Wrong order: requested sorting, reversal, sequence or panel assignment not followed.

Answer NO for chart-design or rendering issues only: axis limits/ticks/labels,
title text, legend, colormap, line style, marker, DPI, size, clipping, overlap,
contrast, or annotations. These are NOT data errors.
If everything matches, answer NO.

First line: YES or NO. If YES, name the exact wrong value/series/column/filter/order
and where you observed it. If you cannot, answer NO."""

def judge_execution(run: Run) -> list[Error]:
    """Whether the run produced a figure to judge at all."""
    if run.figure is None or run.figure.stat().st_size==0:
        return [Error(family=ErrorFamily.EXECUTION_FAILURE,
                      evidence="No decodable figure.png was produced.")]
    try:
        with Image.open(run.figure) as image:
            image.verify()
    except (OSError, ValueError):
        return [Error(family=ErrorFamily.EXECUTION_FAILURE,
                      evidence="figure.png cannot be decoded.")]
    return []


def judge_data_and_chart(run: Run) -> list[Error]:
    """Whether the figure plots the requested data, built the requested way."""
    wrong_data = _ask(
            run,
            ErrorFamily.WRONG_DATA,
            WRONG_DATA_QUESTION,
        )
    wrong_chart = _ask(
            run,
            ErrorFamily.WRONG_CHART,
            "Does the figure fail to follow any part of the requested chart design? "
            "Answer YES or NO, then explain briefly.",
        )
    return wrong_data + wrong_chart

def judge_readability(run: Run) -> list[Error]:
    """Whether the figure can be read."""
    return _ask(
            run,
            ErrorFamily.HARD_TO_READ,
            "Is the rendered figure difficult or impossible to read? "
            "Answer YES or NO, then explain briefly.",
        )
    


def validate(run: Run) -> list[Error]:
    """Everything wrong with one run."""
    execution = judge_execution(run)
    if execution:
        return execution
    return judge_data_and_chart(run) + judge_readability(run)
