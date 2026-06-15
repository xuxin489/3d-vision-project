from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class ActionCandidate:
    id: str
    label: str
    prerequisites: List[str] = field(default_factory=list)
    aliases: List[str] = field(default_factory=list)
    source: str = "provided"


@dataclass(frozen=True)
class Observation:
    time: float
    scores: Dict[str, float] = field(default_factory=dict)
    progress: Dict[str, float] = field(default_factory=dict)
    caption: Optional[str] = None
    frame_path: Optional[str] = None
    gripper_state: Optional[str] = None
    contact_object: Optional[str] = None
    main_object: Optional[str] = None
    motion_direction: Optional[str] = None
    object_state: Optional[str] = None


@dataclass(frozen=True)
class Episode:
    episode_id: str
    task: str
    observations: List[Observation]
    actions: List[ActionCandidate] = field(default_factory=list)
    global_understanding: Dict[str, Any] = field(default_factory=dict)
    segment_proposals: List["SegmentProposal"] = field(default_factory=list)


@dataclass(frozen=True)
class SegmentProposal:
    start_time: float
    end_time: float
    start_index: int
    end_index: int
    description: str = ""
    object: Optional[str] = None


@dataclass(frozen=True)
class Segment:
    action_id: str
    label: str
    start_time: float
    end_time: float
    start_index: int
    end_index: int
    confidence: float
    object: Optional[str] = None
    description: Optional[str] = None
    reason: Optional[str] = None


@dataclass(frozen=True)
class CorrectionEvent:
    index: int
    time: float
    raw_action: str
    corrected_action: str
    reason: str
    raw_confidence: float
    corrected_confidence: float
