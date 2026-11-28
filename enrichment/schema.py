"""Pydantic models of the news classification (LLM input, LLM output, stored label)."""

from __future__ import annotations

import copy
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Direction = Literal["fortalece_real", "enfraquece_real", "neutro"]
Topic = Literal[
    "politica_monetaria_br", "fiscal_br", "politica_br", "fed_eua",
    "macro_global", "commodities", "fluxo_cambial", "outro",
]
Horizon = Literal["curto", "medio", "longo"]

RATIONALE_MAX = 200


class NewsItem(BaseModel):
    """One article to classify (what the LLM sees is only title + description)."""

    model_config = ConfigDict(frozen=True)

    news_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    description: str | None = None
    published_at_utc: datetime | None = None
    language: str | None = None


class NewsClassification(BaseModel):
    """Labels of one article, as returned by the LLM (without the id)."""

    model_config = ConfigDict(extra="ignore")

    relevance: float = Field(ge=0.0, le=1.0, description="0 = irrelevante para USD/BRL, 1 = efeito direto forte")
    direction_brl: Direction
    confidence: float = Field(ge=0.0, le=1.0)
    topic: Topic
    horizon: Horizon | None = None
    rationale: str = Field(min_length=1, max_length=RATIONALE_MAX)
    # prompt v2+: the headline only reports the move of the dollar/market ("dólar fecha em alta") without a cause.
    # Optional so classify_v1 answers and cached labels (without the field) stay valid.
    is_market_recap: bool | None = None

    @field_validator("rationale", mode="before")
    @classmethod
    def _trim_rationale(cls, v: Any) -> Any:
        """Collapse whitespace and cut to RATIONALE_MAX chars (the API ignores maxLength)."""
        if not isinstance(v, str):
            return v
        v = " ".join(v.split())
        return v if len(v) <= RATIONALE_MAX else v[: RATIONALE_MAX - 1].rstrip() + "…"


class LabelOut(NewsClassification):
    """One element of the batch answer: classification + the short id we sent."""

    id: str = Field(min_length=1)


class BatchOut(BaseModel):
    """Shape of the whole batch answer (used only to build the JSON schema sent to the API)."""

    labels: list[LabelOut]


def _inline_refs(schema: dict[str, Any]) -> dict[str, Any]:
    """Resolve local `$ref`s so the schema has no `$defs` (safer across providers)."""
    schema = copy.deepcopy(schema)
    defs = schema.pop("$defs", {})

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str) and ref.startswith("#/$defs/"):
                return walk(copy.deepcopy(defs[ref.split("/")[-1]]))
            # drop JSON-schema "title" annotations, never a property that happens to be named title
            return {k: walk(v) for k, v in node.items() if not (k == "title" and isinstance(v, str))}
        if isinstance(node, list):
            return [walk(x) for x in node]
        return node

    return walk(schema)


OPTIONAL_FIELDS = ("is_market_recap",)  # asked only by the prompts that mention them


def batch_json_schema(fields: tuple[str, ...] = ()) -> dict[str, Any]:
    """JSON schema of BatchOut with refs inlined (for response_json_schema / Ollama `format`).

    `id` is moved to the first property: models emit keys in schema order, and writing the id
    first anchors each object to the right article. Optional fields (OPTIONAL_FIELDS) are left out unless listed
    in `fields`, so the request of a prompt that does not ask for them stays the same; a listed one is required.
    """
    schema = _inline_refs(BatchOut.model_json_schema())
    item = schema["properties"]["labels"]["items"]
    props = item["properties"]
    drop = [f for f in OPTIONAL_FIELDS if f not in fields]
    item["properties"] = {"id": props["id"], **{k: v for k, v in props.items() if k != "id" and k not in drop}}
    req = [r for r in item.get("required", []) if r not in drop]
    for f in fields:
        if f in item["properties"] and f not in req:
            req.append(f)
            item["properties"][f] = {"type": "boolean"}
    item["required"] = req
    return schema
