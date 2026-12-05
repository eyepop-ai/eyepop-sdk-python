"""Source outputs: where a source's results go besides the caller (eyepop-instance ADR-0035, spec 027).

Every source can carry `outputs`, a list naming where its results go for as long as the source lives,
and `events`, the prediction events the caller itself gets back. The wire spells both in camelCase, as
these models do.

The pipeline API (pipeline mode), and a relayed pipeline on an instance, deliver webhook and dataset
outputs only, and only the events in `CLOUD_OUTPUT_EVENTS`. An instance's own session routes also deliver MQTT, NATS and, where
the instance turns on `outputs-allow-stdout`, stdout.

The models refuse what the server refuses, so a mistake fails before the source is sent. The server
checks again, and alone decides what only it can know, such as whether a webhook's host is public.
"""
import enum
import math
import re
from collections.abc import Iterable, Sequence
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import AliasChoices, BaseModel, Field, field_validator, model_validator


class OutputEvent(enum.StrEnum):
    """The events a source's output can take, and, the first three, the caller's own `events`."""

    PREDICTION_MADE = "prediction.made"
    """Every live prediction, every frame."""
    PREDICTION_TRACKED = "prediction.tracked"
    """A live prediction that starts or ends a track (its `track_events`), sent whole."""
    PREDICTION_SELECTED = "prediction.selected"
    """A selected prediction (`"selected": true`, about a past frame), in the order it arrived."""
    STREAM_STATUS_CHANGED = "stream.status_changed"
    """The source's start (`running`) and end (`completed`, `error`, `stopped` or `preempted`)."""


PREDICTION_EVENTS: tuple[str, ...] = (
    OutputEvent.PREDICTION_MADE.value,
    OutputEvent.PREDICTION_TRACKED.value,
    OutputEvent.PREDICTION_SELECTED.value,
)
"""The events a caller's own `events` may name."""

CLOUD_OUTPUT_EVENTS: tuple[str, ...] = PREDICTION_EVENTS + (OutputEvent.STREAM_STATUS_CHANGED.value,)
"""The events the pipeline API, and a relayed pipeline, deliver to an output."""

CLOUD_OUTPUT_TYPES: tuple[str, ...] = ("webhook", "dataset")
"""The output types the pipeline API, and a relayed pipeline, deliver."""


class OutputFormat(enum.StrEnum):
    """What an output's event carries."""

    FULL = "full"
    """The envelope and its content, the default."""
    ENVELOPE_ONLY = "envelopeOnly"
    CONTENT_ONLY = "contentOnly"


DATASET_IMAGE_EVENTS: tuple[str, ...] = (
    OutputEvent.PREDICTION_TRACKED.value,
    OutputEvent.PREDICTION_SELECTED.value,
    OutputEvent.STREAM_STATUS_CHANGED.value,
)
"""The events a dataset output in image mode takes. It ignores stream.status_changed."""

MAX_ASSETS_PER_MINUTE = 6
MAX_DATASET_TAGS = 32
MAX_DATASET_TAG_BYTES = 128
MAX_ANNOTATION_SOURCE_LENGTH = 128

MAX_QUEUE = 100_000
MAX_BATCH_EVENTS = 1000
MAX_BATCH_DELAY_SECS = 60.0
MAX_GIVE_UP_AFTER_SECS = 3600.0
DEFAULT_INITIAL_BACKOFF_SECS = 1.0
DEFAULT_MAX_BACKOFF_SECS = 60.0

_DURATION_UNITS = {
    "ns": 1e-9, "us": 1e-6, "µs": 1e-6, "μs": 1e-6, "ms": 1e-3, "s": 1.0, "m": 60.0, "h": 3600.0,
}
_DURATION_PART = re.compile(r"(\d+\.?\d*|\.\d+)(ns|us|µs|μs|ms|s|m|h)")


def _duration_seconds(value: str) -> float | None:
    """The seconds a Go duration string (`"500ms"`, `"1m30s"`) stands for, or None when it is not one."""
    text = value
    sign = 1.0
    if text and text[0] in "+-":
        sign = -1.0 if text[0] == "-" else 1.0
        text = text[1:]
    if text == "0":
        return 0.0
    if not text:
        return None
    total, at = 0.0, 0
    while at < len(text):
        match = _DURATION_PART.match(text, at)
        if match is None:
            return None
        total += float(match.group(1)) * _DURATION_UNITS[match.group(2)]
        at = match.end()
    return sign * total if math.isfinite(total) else None


def _checked_duration(value: str | None, at: str) -> str | None:
    if value is None:
        return None
    seconds = _duration_seconds(value)
    if seconds is None:
        raise ValueError(f'{at} is not a duration: {value!r} (write it as Go does, such as "500ms", "2s" or "1m")')
    if seconds <= 0:
        raise ValueError(f"{at} must be above 0")
    return value


class WebhookTarget(BaseModel):
    """Where a webhook output posts its events."""

    url: str = Field(description="An http or https url with a host. Redirects are not followed.")
    timeout: str | None = Field(default=None, description='Each request\'s timeout, a duration such as "5s".')
    headers: dict[str, str] | None = Field(
        default=None, description="Headers sent with each request, such as Authorization. Never echoed or logged.")

    @field_validator("url")
    @classmethod
    def _url_is_http(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("webhook.url is required")
        try:
            parts = urlsplit(value.strip())
            host = parts.hostname
        except ValueError as e:
            raise ValueError("webhook.url is not a url") from e
        if parts.scheme not in ("http", "https"):
            raise ValueError("webhook.url must be an http or https url")
        if not host:
            raise ValueError("webhook.url has no host")
        return value

    @field_validator("timeout")
    @classmethod
    def _timeout_is_a_duration(cls, value: str | None) -> str | None:
        return _checked_duration(value, "webhook.timeout")


class MqttTls(BaseModel):
    """An MQTT output's TLS: the wire takes no certificate files."""

    serverName: str | None = None
    insecureSkipVerify: bool | None = None


class MqttTarget(BaseModel):
    """Where an MQTT output publishes. An instance's session routes only: the pipeline API delivers webhooks and datasets."""

    brokerUrl: str = Field(description="The broker's url, such as tcp://broker:1883.")
    clientId: str | None = None
    username: str | None = None
    password: str | None = None
    topicPrefix: str | None = None
    qos: int | None = Field(default=None, ge=0, le=2)
    retained: bool | None = None
    connectTimeout: str | None = None
    publishTimeout: str | None = None
    keepAlive: str | None = None
    maxReconnectInterval: str | None = None
    cleanSession: bool | None = None
    tls: MqttTls | None = None

    @field_validator("brokerUrl")
    @classmethod
    def _broker_url_is_set(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("mqtt.brokerUrl is required")
        return value

    @field_validator("connectTimeout", "publishTimeout", "keepAlive", "maxReconnectInterval")
    @classmethod
    def _durations(cls, value: str | None, info: Any) -> str | None:
        return _checked_duration(value, f"mqtt.{info.field_name}")


class NatsTarget(BaseModel):
    """Where a NATS output publishes. An instance's session routes only: the pipeline API delivers webhooks and datasets."""

    url: str = Field(description="The server's url, such as nats://nats:4222.")
    subjectPrefix: str | None = None
    connectTimeout: str | None = None

    @field_validator("url")
    @classmethod
    def _url_is_set(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("nats.url is required")
        return value

    @field_validator("connectTimeout")
    @classmethod
    def _connect_timeout_is_a_duration(cls, value: str | None) -> str | None:
        return _checked_duration(value, "nats.connectTimeout")


def _camel(name: str, camel: str) -> Any:
    """Takes the snake_case name and the wire's camelCase one, and is sent as the latter (with `by_alias`)."""
    return {"validation_alias": AliasChoices(name, camel), "serialization_alias": camel}


class DatasetTarget(BaseModel):
    """The dataset a dataset output writes to: one asset per event that passes the throttle (ADR-0037).

    Each asset is the event's frame (a video or live source's, read from its recording) or the still image,
    with the prediction as an `auto` annotation and `source_metadata` (stream, source, media time,
    capture time, tags) to query it by. The annotation's `source` is `pop:<annotation_source>`, and
    `pop:inline` without one. The caller must be allowed to write to the dataset; the server checks that
    when the source starts. Sent in camelCase (`datasetUuid`, `maxAssetsPerMinute`, `annotationSource`).
    """

    dataset_uuid: str = Field(description="The dataset to write to.", **_camel("dataset_uuid", "datasetUuid"))
    mode: Literal["image", "video"] = Field(
        default="image", description="image, one asset per event; video is not supported yet.")
    partition: str | None = Field(default=None, description="The partition the assets go to, such as train.")
    tags: list[str] | None = Field(
        default=None, description="Tags on each asset's source_metadata, at most 32 of 128 bytes each.")
    max_assets_per_minute: int | None = Field(
        default=None, ge=1, le=MAX_ASSETS_PER_MINUTE,
        description="The most assets the output writes a minute, 1 to 6; 6 when unset. Others are skipped.",
        **_camel("max_assets_per_minute", "maxAssetsPerMinute"))
    annotation_source: str | None = Field(
        default=None, max_length=MAX_ANNOTATION_SOURCE_LENGTH,
        description="The auto-annotator group the assets' annotations land in: their source is "
                    "pop:<annotation_source>, and pop:inline when unset. At most 128 characters, no '/' and "
                    "no control characters.",
        **_camel("annotation_source", "annotationSource"))

    @field_validator("dataset_uuid")
    @classmethod
    def _dataset_uuid_is_set(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("dataset.datasetUuid is required")
        return value

    @field_validator("mode")
    @classmethod
    def _mode_is_image(cls, value: str) -> str:
        if value == "video":
            raise ValueError("a dataset output's video mode is not supported yet")
        return value

    @field_validator("annotation_source")
    @classmethod
    def _annotation_source_is_a_label(cls, value: str | None) -> str | None:
        if value is None:
            return value
        if not value:
            raise ValueError("dataset.annotationSource is empty")
        if "/" in value:
            raise ValueError("dataset.annotationSource takes no '/'")
        if any(ord(c) < 0x20 or 0x7F <= ord(c) < 0xA0 for c in value):
            raise ValueError("dataset.annotationSource takes no control characters")
        return value

    @field_validator("tags")
    @classmethod
    def _tags_in_range(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return value
        if len(value) > MAX_DATASET_TAGS:
            raise ValueError(f"dataset.tags takes at most {MAX_DATASET_TAGS} tags")
        for i, tag in enumerate(value):
            if not tag.strip():
                raise ValueError(f"dataset.tags[{i}] is empty")
            if len(tag.encode()) > MAX_DATASET_TAG_BYTES:
                raise ValueError(f"dataset.tags[{i}] is longer than {MAX_DATASET_TAG_BYTES} bytes")
        return value


class OutputBatch(BaseModel):
    """Send an output's events as JSON arrays, with `X-EyePop-Event-Count`. Webhook and stdout outputs only."""

    maxEvents: int = Field(ge=1, le=MAX_BATCH_EVENTS, description="The most events in one batch, 1 to 1000.")
    maxDelay: str | None = Field(
        default=None, description='How long a batch waits to fill, a duration above 0 and at most 60s; 1s when unset.')

    @field_validator("maxDelay")
    @classmethod
    def _max_delay_in_range(cls, value: str | None) -> str | None:
        value = _checked_duration(value, "batch.maxDelay")
        if value is not None and (_duration_seconds(value) or 0) > MAX_BATCH_DELAY_SECS:
            raise ValueError("batch.maxDelay must be at most 60s")
        return value


class OutputRetry(BaseModel):
    """How an output retries a failed delivery: backoff from 1s to 60s, given up 10 minutes after the first try."""

    initialBackoff: str | None = Field(default=None, description='The first wait, a duration; 1s when unset.')
    maxBackoff: str | None = Field(
        default=None, description='The longest wait, at least initialBackoff; 60s when unset.')
    giveUpAfter: str | None = Field(
        default=None, description='When an event is given up, after its first try; at most 1h, 10m when unset.')

    @field_validator("initialBackoff", "maxBackoff", "giveUpAfter")
    @classmethod
    def _durations(cls, value: str | None, info: Any) -> str | None:
        return _checked_duration(value, f"retry.{info.field_name}")

    @model_validator(mode="after")
    def _policy_in_range(self) -> "OutputRetry":
        give_up = _duration_seconds(self.giveUpAfter) if self.giveUpAfter is not None else None
        if give_up is not None and give_up > MAX_GIVE_UP_AFTER_SECS:
            raise ValueError("retry.giveUpAfter must be at most 1h")
        initial = (_duration_seconds(self.initialBackoff) if self.initialBackoff is not None
                   else DEFAULT_INITIAL_BACKOFF_SECS)
        most = _duration_seconds(self.maxBackoff) if self.maxBackoff is not None else DEFAULT_MAX_BACKOFF_SECS
        if initial is not None and most is not None and most < initial:
            raise ValueError("retry.maxBackoff must be at least retry.initialBackoff")
        return self


class Output(BaseModel):
    """One place a source's results go besides the caller, for as long as the source lives.

    A webhook output, which the pipeline API and an instance both deliver::

        Output(name="crm", type="webhook",
               webhook=WebhookTarget(url="https://hooks.example.com/eyepop",
                                     headers={"Authorization": "Bearer ..."}),
               events=[OutputEvent.PREDICTION_SELECTED, OutputEvent.STREAM_STATUS_CHANGED])

    A dataset output, which writes the frames of tracked or selected predictions to a dataset::

        Output(name="ds", type="dataset",
               dataset=DatasetTarget(dataset_uuid="...", partition="train", tags=["site:berlin"]),
               events=[OutputEvent.PREDICTION_TRACKED])

    Without `events` an output gets `prediction.made` and `stream.status_changed`. `prediction.made`
    already holds every tracked prediction, so naming it with `prediction.tracked` is refused. Delivery
    is at least once and in order per output; each event's `event_id` (the webhook's
    `X-EyePop-Event-ID`) is the same on every retry and in every output, for de-duplication.
    """

    name: str = Field(description="The output's name, unique among the source's outputs.")
    type: Literal["webhook", "dataset", "mqtt", "nats", "stdout"] = Field(
        description="webhook and dataset everywhere; mqtt, nats and stdout on an instance's session routes only.")
    events: list[str] | None = Field(
        default=None, description="The events the output takes; prediction.made and stream.status_changed when unset.")
    format: OutputFormat | None = Field(default=None, description="full (the default), envelopeOnly or contentOnly.")
    queue: int | None = Field(
        default=None, ge=0, le=MAX_QUEUE,
        description="The events the output queues, dropping the oldest when full; 1000 when unset or 0.")
    webhook: WebhookTarget | None = None
    mqtt: MqttTarget | None = None
    nats: NatsTarget | None = None
    dataset: DatasetTarget | None = None
    batch: OutputBatch | None = None
    retry: OutputRetry | None = None

    @field_validator("name")
    @classmethod
    def _name_is_set(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("name is required")
        return value

    @field_validator("events")
    @classmethod
    def _events_are_not_made_and_tracked(cls, value: list[str] | None) -> list[str] | None:
        if value is not None:
            value = [str(event) for event in value]
            _check_made_and_tracked(value, "events")
        return value

    @model_validator(mode="after")
    def _target_matches_type(self) -> "Output":
        if self.type == "webhook" and self.webhook is None:
            raise ValueError("webhook.url is required for a webhook output")
        if self.type == "mqtt" and self.mqtt is None:
            raise ValueError("mqtt.brokerUrl is required for an mqtt output")
        if self.type == "nats" and self.nats is None:
            raise ValueError("nats.url is required for a nats output")
        if self.type == "dataset":
            if self.dataset is None:
                raise ValueError("dataset.datasetUuid is required for a dataset output")
            if self.batch is not None:
                raise ValueError("batch is not taken by a dataset output")
            for event in self.events or []:
                if event.strip() == OutputEvent.PREDICTION_MADE.value:
                    raise ValueError("not supported: a dataset output in image mode takes prediction.tracked or "
                                     "prediction.selected")
                if event.strip() not in DATASET_IMAGE_EVENTS:
                    raise ValueError(f'a dataset output does not take event "{event}"; allowed: '
                                     f'{", ".join(DATASET_IMAGE_EVENTS)}')
        if self.batch is not None and self.type not in ("webhook", "stdout"):
            raise ValueError("batch is for webhook and stdout outputs only")
        return self

    def wire(self) -> dict[str, Any]:
        """The output as a source's `outputs` carries it."""
        return self.model_dump(mode="json", exclude_none=True, by_alias=True)


def _check_made_and_tracked(events: Sequence[str], at: str) -> None:
    names = [event.strip() for event in events]
    if OutputEvent.PREDICTION_MADE.value in names and OutputEvent.PREDICTION_TRACKED.value in names:
        raise ValueError(f"{at}: prediction.made already holds every tracked prediction; "
                         "name one of prediction.made and prediction.tracked")


def to_outputs(outputs: Iterable[Output | dict[str, Any]] | None) -> list[Output] | None:
    """A method's `outputs` as Output models: each dict is validated as one."""
    if outputs is None:
        return None
    return [o if isinstance(o, Output) else Output.model_validate(o) for o in outputs]


def to_events(events: Iterable[str] | None) -> list[str] | None:
    """A method's `events` as the plain strings the wire takes."""
    if events is None:
        return None
    if isinstance(events, str):
        raise ValueError("events is a list of event names, not one string")
    return [str(event) for event in events]


def check_outputs(outputs: Sequence[Output], cloud: bool, *, group: bool = False, moving: bool = False) -> None:
    """Refuse outputs the server refuses as a whole, or for the source they are on.

    Two outputs may not share a name. Where the cloud delivers them (the pipeline API, a relayed
    pipeline), only webhooks, datasets and the events in CLOUD_OUTPUT_EVENTS are taken. A dataset output
    is not taken on a group, and on a source known to be video or live (`moving`) its `events` must name
    prediction.tracked or prediction.selected; stream.status_changed alone writes nothing. A url or asset source whose kind the SDK does not
    know is left to the server.
    """
    names: dict[str, int] = {}
    for i, output in enumerate(outputs):
        name = output.name.strip()
        if name in names:
            raise ValueError(f'outputs[{i}].name "{name}" is also the name of outputs[{names[name]}]')
        names[name] = i
        if output.type == "dataset":
            if group:
                raise ValueError(f'outputs[{i}] "{name}": a dataset output is not supported on a group yet')
            if moving and not any(event.strip() in (OutputEvent.PREDICTION_TRACKED.value,
                                                    OutputEvent.PREDICTION_SELECTED.value)
                                  for event in output.events or []):
                raise ValueError(f'outputs[{i}] "{name}": a dataset output on a video or live source must name '
                                 'its events: prediction.tracked for a detection dataset, prediction.selected for '
                                 'a best shot per track')
        if not cloud:
            continue
        if output.type not in CLOUD_OUTPUT_TYPES:
            raise ValueError(f'outputs[{i}].type "{output.type}" is not delivered here; allowed: '
                             f'{", ".join(CLOUD_OUTPUT_TYPES)} (the pipeline API and a relayed pipeline deliver '
                             'webhooks and datasets only)')
        for j, event in enumerate(output.events or []):
            if event.strip() not in CLOUD_OUTPUT_EVENTS:
                raise ValueError(f'outputs[{i}].events[{j}] "{event}" is not delivered here; allowed: '
                                 f'{", ".join(CLOUD_OUTPUT_EVENTS)}')


def check_caller_events(events: Sequence[str], still: bool) -> None:
    """Refuse a caller's `events` the server refuses.

    Each must be a prediction event, prediction.made and prediction.tracked do not go together, and
    still images (a group or an image upload) must take prediction.made, since their predictions never
    start a track and nothing else would come back.
    """
    for i, event in enumerate(events):
        if event.strip() not in PREDICTION_EVENTS:
            raise ValueError(f'events[{i}] "{event}" is not a prediction event; allowed: '
                             f'{", ".join(PREDICTION_EVENTS)}')
    _check_made_and_tracked(events, "events")
    if still and OutputEvent.PREDICTION_MADE.value not in [event.strip() for event in events]:
        raise ValueError("events must take prediction.made for still images (a group or an image upload): "
                         "their predictions never start a track, so nothing else would come back")
