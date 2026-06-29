"""
本地文件读取工具。
"""
from __future__ import annotations

from pathlib import Path

from langchain.agents import Tool


def read_local_file(file_path: str) -> str:
    """读取本地文本文件的前若干行。"""
    path = Path(file_path).expanduser().resolve()
    if not path.exists():
        return f"文件不存在：{path}"
    if not path.is_file():
        return f"目标不是文件：{path}"

    try:
        content = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return f"文件不是 UTF-8 文本：{path}"

    lines = content.splitlines()
    preview = "\n".join(lines[:30])
    return f"文件预览（前 30 行）：\n{preview}"


def build_file_tool() -> Tool:
    """导出文件读取工具。"""
    return Tool(
        name="LocalFileReader",
        func=read_local_file,
        description="读取本地 UTF-8 文本文件，适合查看知识库或配置文件内容。",
    )
