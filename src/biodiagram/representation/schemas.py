"""Shared schemas for scene graph representations."""

from typing import Optional

from pydantic import BaseModel, Field


class SceneGraphNode(BaseModel):
    """Represents an individual biological diagram element."""

    node_id: str
    label: Optional[str] = None
    element_type: str
    x: float
    y: float
    width: Optional[float] = None
    height: Optional[float] = None
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class SceneGraphEdge(BaseModel):
    """Represents a relationship between two scene graph nodes."""

    edge_id: str
    source_node_id: str
    target_node_id: str
    relation_type: str
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class SceneGraphLabel(BaseModel):
    """Represents a recognized text label in a diagram."""

    label_id: str
    text: str
    x: float
    y: float
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class SceneGraph(BaseModel):
    """Complete structured representation of a biological diagram."""

    nodes: list[SceneGraphNode] = Field(default_factory=list)
    edges: list[SceneGraphEdge] = Field(default_factory=list)
    labels: list[SceneGraphLabel] = Field(default_factory=list)
