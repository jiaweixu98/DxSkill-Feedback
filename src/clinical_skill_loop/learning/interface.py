"""Opt-in schema clarification; validation and evidence boundaries are unchanged."""
from typing import Annotated
from pydantic import Field


def explicit_annotations(function):
    if function.__name__ == "read_case":
        function.__annotations__["offset"] = Annotated[int, Field(ge=0, description="Character offset. Use 0 for the first page, then copy the returned next_offset into this argument. For example next_offset=6000 means offset=6000, not 0. Stop reading when next_offset is null.")]
        function.__defaults__ = None
    elif function.__name__ == "validate_skills":
        function.__annotations__["proposal"] = Annotated[dict, Field(json_schema_extra={
        "type": "object", "properties": {
            "rationale": {"type": "string", "description": "Optional explanation"},
            "changes": {"type": "array", "items": {"type": "object", "properties": {
                "action": {"type": "string", "enum": ["upsert", "delete"]},
                "name": {"type": "string"}, "description": {"type": "string", "maxLength": 500},
                "body": {"type": "string"}}, "required": ["action", "name"],
                "additionalProperties": False,
                "description": "upsert requires action,name,description,body; delete requires only action,name"}}},
        "required": ["changes"], "additionalProperties": False
    })]
