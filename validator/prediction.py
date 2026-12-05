"""The shape of the file a validator writes, and the four families it reports in.

Every error belongs to exactly one family, chosen by where the evidence for it is
found: the trajectory, the numbers a figure records, the structure it records, or
the rendered image. ASSIGNMENT.md defines each family and the rules for choosing
between them.
规定验证器生成的文件的格式，以及它所报告的四个类别。
每个错误都属于且仅属于一个类别，ASSIGNMENT.md 定义了每个类别以及在它们之间进行选择的规则。
"""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class ErrorFamily(StrEnum):
    """枚举所有的类型"""
    EXECUTION_FAILURE = "execution_failure"
    WRONG_DATA = "wrong_data"
    WRONG_CHART = "wrong_chart"
    HARD_TO_READ = "hard_to_read"


class Error(BaseModel):
    """一条错误的格式"""
    model_config = ConfigDict(extra="forbid") #禁止传入模型未定义的字段

    family: ErrorFamily  #必须是 4 种错误类别之一
    evidence: str = Field(min_length=1)  #字符串，至少 1 个字符（即非空）


class Prediction(BaseModel):
    """一次运行的结果"""
    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(min_length=1) #必填、非空的运行 ID
    errors: list[Error] #必填，由Error 对象组成的列表（可以为空列表）


class PredictionFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    predictions: list[Prediction] #文件包含多个 Prediction


ERROR_FAMILIES: tuple[str, ...] = tuple(family.value for family in ErrorFamily)

#: Terminal. A run labelled with this one is graded on it alone, because a figure
#: that does not exist reveals nothing about the other three.
TERMINAL_FAMILY: str = ErrorFamily.EXECUTION_FAILURE.value
