from typing import Any, List

from pydantic import AliasChoices, BaseModel, Field

from eyepop.data.types.common import Contour, Depth, Mask, Point2d, Point3d


class PredictedClass(BaseModel):
    id: int | None = None
    confidence: float | None = None
    classLabel: str
    category: str | None = None


class PredictedEmbedding(BaseModel):
    x: float | None = None
    y: float | None = None
    embedding: List[float]
    category: str | None = None


class PredictedText(BaseModel):
    id: int | None = None
    confidence: float | None = None
    text: str
    category: str | None = None


class PredictedMesh(BaseModel):
    id: int | None = None
    category: str | None = None
    confidence: float = None  # type: ignore[assignment]
    points: List[Point3d]


class PredictedKeyPoint(Point3d):
    id: int | None = None
    confidence: float | None = None
    classLabel: str | None = None
    category: str | None = None
    visible: bool | None = None


class PredictedKeyPoints(BaseModel):
    category: str | None = None
    type: str | None = None
    points: List[PredictedKeyPoint]


class PredictedObject(PredictedClass):
    trackId: int | None = None
    x: float
    y: float
    width: float
    height: float
    orientation: float | None = None
    outline: List[Point2d] | None = None
    contours: List[Contour] | None = None
    mask: Mask | None = None
    objects: List["PredictedObject"] | None = None
    classes: List[PredictedClass] | None = None
    texts: List[PredictedText] | None = None
    # "meshs" is the spelling predictions and stored annotations carried before "meshes"
    meshes: List[PredictedMesh] | None = Field(default=None, validation_alias=AliasChoices("meshes", "meshs"))
    keyPoints: List[PredictedKeyPoints] | None = None
    details: List[dict[str, Any]] | None = None


class PredictedMotion(BaseModel):
    begin_timestamp: int
    finished_timestamp: int | None = None


class Prediction(BaseModel):
    """Represents a prediction for an asset or a chunk of an asset."""

    backlog: bool | None = Field(
        default=None,
        description="Set on a prediction of a relay's caught-up backlog: media an on-premise instance held back "
        "while it could not reach the cloud, uploaded once it could. It comes first in the prediction, in its "
        "outputs' events too, so a receiver tells caught-up frames from live ones. Absent on a live prediction.",
    )
    source_width: float = Field(
        description="The width of the source coordinate system for all prediction coordinates."
    )
    source_height: float = Field(
        description="The height of the source coordinate system for all prediction coordinates."
    )
    timestamp: int | None = Field(
        default=None,
        description="Temporal offset of prediction from start of the media (video or audio) in nano seconds.",
    )
    captured_at: int | None = Field(
        default=None,
        description="Real time when the media was captured as epoch timestamp in nano seconds. "
        "Only provided if source provides this timestamp e.g. as timestamp/x-ntp in RTSP.",
    )
    duration: int | None = Field(
        default=None,
        description="Temporal length of the chunk that was the source for this prediction in nano seconds.",
    )
    offset: int | None = Field(
        default=None,
        description="A media specific offset. For video frames, this is the frame number of prediction. "
        "For audio samples, this is the offset of the first sample for this prediction.",
    )
    offset_duration: int | None = Field(
        default=None,
        description="Offset length of the chunk used for this prediction. It has the same format as offset.",
    )

    source_id: str | None = Field(
        default=None,
        description="Identifier for the source media (asset UUID, URL, or filename)",
    )
    seconds: float | None = Field(
        default=None,
        description="Temporal offset in seconds (convenience field, equivalent to timestamp / 1e9)",
    )
    selected: bool | None = Field(
        default=None,
        description="Set on a selected prediction: the results of a select_crop or select_full forward for one "
        "track. It arrives after later predictions, carries the timestamp of the past frame that was selected, "
        "and its selected object's trackId links it to the live predictions of that track.",
    )

    compute_units: float | None = Field(
        default=None,
        description="Compute units the frame's remote calls (a VLM ability's calls to vlm-server) used, in whole "
        "units. Absent when they used none, as for a local model.",
    )
    milli_compute_units: int | None = Field(
        default=None,
        description="The same in milli compute units; from prediction version 4.",
    )

    objects: List[PredictedObject] | None = None
    classes: List[PredictedClass] | None = None
    texts: List[PredictedText] | None = None
    # "meshs" is the spelling predictions and stored annotations carried before "meshes"
    meshes: List[PredictedMesh] | None = Field(default=None, validation_alias=AliasChoices("meshes", "meshs"))
    keyPoints: List[PredictedKeyPoints] | None = None
    embeddings: List[PredictedEmbedding] | None = None
    details: List[dict[str, Any]] | None = None
    motions: List[PredictedMotion] | None = None
    depth: Depth | None = None
