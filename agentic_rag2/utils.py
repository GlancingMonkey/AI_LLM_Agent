"""
협업형 목차 작성 LangGraph 에이전트 - 유틸리티 모듈 (utils.py)

- save_state(state, file_path): 그래프 상태(messages, tasks 포함)를 JSON 파일로 저장
- get_outline(current_path): current_path 경로의 outline.md 파일 내용 읽기
- save_outline(current_path, outline): current_path 경로에 outline.md 파일 저장
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from pydantic import BaseModel

# 동일 폴더 내 파이썬 모듈 직접 참조 (same-folder-py-import 규칙 준수)
from models import Task


def _serialize_value(value: Any) -> Any:
    """LangChain 메시지, Task, Document 등 복합 객체를 JSON 직렬화 가능한 형태로 변환합니다."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Task):
        return value.to_dict()
    if isinstance(value, BaseMessage):
        return {
            "type": getattr(value, "type", value.__class__.__name__),
            "name": getattr(value, "name", None),
            "content": value.content,
        }
    if isinstance(value, Document):
        return {
            "page_content": value.page_content,
            "metadata": _serialize_value(value.metadata),
        }
    if isinstance(value, BaseModel):
        return value.model_dump()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _serialize_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_serialize_value(item) for item in value]
    return str(value)


def save_state(state: dict, file_path: str = "./outputs/state.json") -> str:
    """
    현재 그래프 state(직렬화 가능한 메시지·Task 포함)를 JSON 파일로 저장합니다.

    Args:
        state: LangGraph 상태 딕셔너리
        file_path: 저장할 JSON 파일 경로 (기본값: "./outputs/state.json")

    Returns:
        저장된 파일 경로 문자열
    """
    target = Path(file_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    serialized = _serialize_value(state)
    with target.open("w", encoding="utf-8") as f:
        json.dump(serialized, f, ensure_ascii=False, indent=2)

    return str(target)


def _resolve_outline_path(current_path: str) -> Path:
    """current_path가 디렉터리면 outline.md를 붙이고, 이미 .md 파일이면 그대로 사용합니다."""
    path_obj = Path(current_path) if current_path else Path("./outputs")
    if path_obj.suffix.lower() == ".md":
        return path_obj
    return path_obj / "outline.md"


def get_outline(current_path: str) -> str:
    """
    current_path 경로의 outline.md 파일 내용을 읽어 문자열로 반환합니다.
    파일이 존재하지 않으면 빈 문자열("")을 반환합니다.
    """
    outline_file = _resolve_outline_path(current_path)
    if not outline_file.exists() or not outline_file.is_file():
        return ""
    return outline_file.read_text(encoding="utf-8")


def save_outline(current_path: str, outline: str) -> str:
    """
    current_path 디렉터리에 outline.md 파일로 outline 내용을 저장하고
    저장된 파일 경로를 반환합니다.
    """
    outline_file = _resolve_outline_path(current_path)
    outline_file.parent.mkdir(parents=True, exist_ok=True)
    outline_file.write_text(outline or "", encoding="utf-8")
    return str(outline_file)


if __name__ == "__main__":
    sample_dir = "./outputs"
    saved = save_outline(sample_dir, "# 테스트 목차\n\n## 1장. 개요\n")
    print("Saved outline:", saved)
    print("Loaded outline:", repr(get_outline(sample_dir)))
