from google.protobuf.internal import containers as _containers
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class DetectRequest(_message.Message):
    __slots__ = ("image", "camera_id", "frame_id", "captured_at", "confidence")
    IMAGE_FIELD_NUMBER: _ClassVar[int]
    CAMERA_ID_FIELD_NUMBER: _ClassVar[int]
    FRAME_ID_FIELD_NUMBER: _ClassVar[int]
    CAPTURED_AT_FIELD_NUMBER: _ClassVar[int]
    CONFIDENCE_FIELD_NUMBER: _ClassVar[int]
    image: bytes
    camera_id: str
    frame_id: int
    captured_at: float
    confidence: float
    def __init__(self, image: _Optional[bytes] = ..., camera_id: _Optional[str] = ..., frame_id: _Optional[int] = ..., captured_at: _Optional[float] = ..., confidence: _Optional[float] = ...) -> None: ...

class BoundingBox(_message.Message):
    __slots__ = ("x1", "y1", "x2", "y2")
    X1_FIELD_NUMBER: _ClassVar[int]
    Y1_FIELD_NUMBER: _ClassVar[int]
    X2_FIELD_NUMBER: _ClassVar[int]
    Y2_FIELD_NUMBER: _ClassVar[int]
    x1: float
    y1: float
    x2: float
    y2: float
    def __init__(self, x1: _Optional[float] = ..., y1: _Optional[float] = ..., x2: _Optional[float] = ..., y2: _Optional[float] = ...) -> None: ...

class Detection(_message.Message):
    __slots__ = ("class_name", "class_id", "confidence", "box", "in_roi")
    CLASS_NAME_FIELD_NUMBER: _ClassVar[int]
    CLASS_ID_FIELD_NUMBER: _ClassVar[int]
    CONFIDENCE_FIELD_NUMBER: _ClassVar[int]
    BOX_FIELD_NUMBER: _ClassVar[int]
    IN_ROI_FIELD_NUMBER: _ClassVar[int]
    class_name: str
    class_id: int
    confidence: float
    box: BoundingBox
    in_roi: bool
    def __init__(self, class_name: _Optional[str] = ..., class_id: _Optional[int] = ..., confidence: _Optional[float] = ..., box: _Optional[_Union[BoundingBox, _Mapping]] = ..., in_roi: _Optional[bool] = ...) -> None: ...

class DetectResponse(_message.Message):
    __slots__ = ("camera_id", "frame_id", "detections", "roi_counts", "image_width", "image_height", "inference_ms", "error")
    class RoiCountsEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: int
        def __init__(self, key: _Optional[str] = ..., value: _Optional[int] = ...) -> None: ...
    CAMERA_ID_FIELD_NUMBER: _ClassVar[int]
    FRAME_ID_FIELD_NUMBER: _ClassVar[int]
    DETECTIONS_FIELD_NUMBER: _ClassVar[int]
    ROI_COUNTS_FIELD_NUMBER: _ClassVar[int]
    IMAGE_WIDTH_FIELD_NUMBER: _ClassVar[int]
    IMAGE_HEIGHT_FIELD_NUMBER: _ClassVar[int]
    INFERENCE_MS_FIELD_NUMBER: _ClassVar[int]
    ERROR_FIELD_NUMBER: _ClassVar[int]
    camera_id: str
    frame_id: int
    detections: _containers.RepeatedCompositeFieldContainer[Detection]
    roi_counts: _containers.ScalarMap[str, int]
    image_width: int
    image_height: int
    inference_ms: float
    error: str
    def __init__(self, camera_id: _Optional[str] = ..., frame_id: _Optional[int] = ..., detections: _Optional[_Iterable[_Union[Detection, _Mapping]]] = ..., roi_counts: _Optional[_Mapping[str, int]] = ..., image_width: _Optional[int] = ..., image_height: _Optional[int] = ..., inference_ms: _Optional[float] = ..., error: _Optional[str] = ...) -> None: ...

class DetectBatchRequest(_message.Message):
    __slots__ = ("frames", "confidence")
    FRAMES_FIELD_NUMBER: _ClassVar[int]
    CONFIDENCE_FIELD_NUMBER: _ClassVar[int]
    frames: _containers.RepeatedCompositeFieldContainer[DetectRequest]
    confidence: float
    def __init__(self, frames: _Optional[_Iterable[_Union[DetectRequest, _Mapping]]] = ..., confidence: _Optional[float] = ...) -> None: ...

class DetectBatchResponse(_message.Message):
    __slots__ = ("results", "batch_inference_ms", "engine", "frames_processed")
    RESULTS_FIELD_NUMBER: _ClassVar[int]
    BATCH_INFERENCE_MS_FIELD_NUMBER: _ClassVar[int]
    ENGINE_FIELD_NUMBER: _ClassVar[int]
    FRAMES_PROCESSED_FIELD_NUMBER: _ClassVar[int]
    results: _containers.RepeatedCompositeFieldContainer[DetectResponse]
    batch_inference_ms: float
    engine: str
    frames_processed: int
    def __init__(self, results: _Optional[_Iterable[_Union[DetectResponse, _Mapping]]] = ..., batch_inference_ms: _Optional[float] = ..., engine: _Optional[str] = ..., frames_processed: _Optional[int] = ...) -> None: ...

class HealthCheckRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class HealthCheckResponse(_message.Message):
    __slots__ = ("ready", "model_path", "device", "classes", "engine", "max_batch_frames")
    READY_FIELD_NUMBER: _ClassVar[int]
    MODEL_PATH_FIELD_NUMBER: _ClassVar[int]
    DEVICE_FIELD_NUMBER: _ClassVar[int]
    CLASSES_FIELD_NUMBER: _ClassVar[int]
    ENGINE_FIELD_NUMBER: _ClassVar[int]
    MAX_BATCH_FRAMES_FIELD_NUMBER: _ClassVar[int]
    ready: bool
    model_path: str
    device: str
    classes: _containers.RepeatedScalarFieldContainer[str]
    engine: str
    max_batch_frames: int
    def __init__(self, ready: _Optional[bool] = ..., model_path: _Optional[str] = ..., device: _Optional[str] = ..., classes: _Optional[_Iterable[str]] = ..., engine: _Optional[str] = ..., max_batch_frames: _Optional[int] = ...) -> None: ...
