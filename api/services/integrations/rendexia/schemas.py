"""Rendexia wire contracts.

Compiled-config contract (S3, matching the S1 typed configuration):
Rendexia's outbox POSTs ``RendexiaConfigIngestRequest`` (including typed
``compiledConfig`` inline; maximum raw body 32KB) to
``/api/v1/rendexia/internal/workflows/{workflow_uuid}/config`` with
X-Rendexia-Timestamp (Unix seconds) and X-Rendexia-Signature
(lowercase hex HMAC-SHA256 of
``timestamp + "." + request path + "." + raw request body``; path includes
``/api/v1``).
Each tenant's independent signing secret is provisioned in the Dograh server's
RENDEXIA_SYNC_SECRETS JSON map (tenant UUID -> secret). Never send this key
from a browser. The checksum is SHA-256 of the canonical config JSON
(UTF-8, sorted keys, compact separators, no ASCII escaping), including defaults.
The response echoes correlation_id for outbox acknowledgement. No browser
draft access or tool/credential declarations are part of this contract.
Versions start at 1 and increase by exactly one; an identical current
version may be replayed. Runtime tools require an explicit server-side
RENDEXIA_ALLOWED_TOOL_UUIDS JSON policy mapping tenant UUIDs to lists of
published tool UUIDs; no policy means no custom tools.
The existing ``POST /api/v1/rendexia/organizations`` provisioning endpoint
uses the same signature headers and requires provider_id == tenant_id.
The public turn accepts no ``initial_context``: caller text is a user turn,
never a system prompt or a source of tools. Only the intersection of published
node tools and the server policy can be registered or exposed; knowledge-base
retrieval has no tool UUID and is not available on Rendexia turns. Workflow
transition functions remain available. Tenant config cannot declare tools.
Compiled channels are web, whatsapp and telegram; telegram is typed but not
available for public turns until its transport is verified.
"""

from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator


# ---------------------------------------------------------------------------
# Compiled config (S1/S3 wire contract)
# ---------------------------------------------------------------------------


class StrictConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Identity(StrictConfig):
    name: str = Field(min_length=1, max_length=80)


class BusinessHour(StrictConfig):
    day: Literal[
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
    ]
    opens: str = Field(pattern=r"^(?:[01]\d|2[0-3]):[0-5]\d$")
    closes: str = Field(pattern=r"^(?:[01]\d|2[0-3]):[0-5]\d$")


class BusinessHours(StrictConfig):
    timezone: str = Field(min_length=1)
    windows: list[BusinessHour] = Field(max_length=7)

    @model_validator(mode="after")
    def validate_windows(self) -> "BusinessHours":
        days = [window.day for window in self.windows]
        if len(days) != len(set(days)):
            raise ValueError("Business hours must have unique days")
        if any(window.opens >= window.closes for window in self.windows):
            raise ValueError("Business hours must open before closing")
        return self


class FAQ(StrictConfig):
    question: str = Field(min_length=1, max_length=200)
    answer: str = Field(min_length=1, max_length=300)


class Knowledge(StrictConfig):
    faqs: list[FAQ] = Field(max_length=30)
    serviceRefs: list[UUID] = Field(max_length=20)


class Handoff(StrictConfig):
    template: Literal["standard", "callback"]
    destinationId: UUID | None


class RendexiaCompiledConfig(StrictConfig):
    identity: Identity
    tone: Literal["friendly", "professional", "warm", "concise"]
    greeting: str = Field(max_length=500)
    languages: list[Literal["en", "fr", "ar"]] = Field(min_length=1, max_length=3)
    businessHours: BusinessHours | None = None
    knowledge: Knowledge | None = None
    handoff: Handoff | None = None
    channels: list[Literal["web", "whatsapp", "telegram"]] = Field(
        min_length=1, max_length=3
    )
    additionalInstructions: str | None = Field(default=None, max_length=1500)
    voiceSelection: Literal["default", "warm", "clear"] | None = None


class RendexiaConfigIngestRequest(StrictConfig):
    tenant_id: UUID
    organization_id: int = Field(gt=0)
    version: int = Field(gt=0)
    checksum: str = Field(pattern=r"^[0-9a-f]{64}$")
    correlation_id: str = Field(min_length=1, max_length=128)
    compiledConfig: RendexiaCompiledConfig


class RendexiaConfigAck(StrictConfig):
    tenant_id: UUID
    organization_id: int
    workflow_uuid: str
    version: int
    checksum: str
    correlation_id: str


# ---------------------------------------------------------------------------
# Public turn contract
# ---------------------------------------------------------------------------


class RendexiaTurnRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=4000)
    conversation_id: str = Field(min_length=1, max_length=256)
    tenant_id: str
    customer_phone: str | None = None
    customer_name: str | None = None
    locale: str = "fr"
    channel: Literal["whatsapp", "web", "telegram"] = "whatsapp"


class RendexiaTurnResponse(BaseModel):
    """Snake-case response contract consumed by Rendexia."""

    reply_text: str
    conversation_id: str
    workflow_run_id: int | None = None
    state: str = "completed"
    suggested_action: str | None = None
    metadata: dict[str, Any] | None = None


# ---------------------------------------------------------------------------
# Organization provisioning contract
# ---------------------------------------------------------------------------


class RendexiaOrgProvisionRequest(BaseModel):
    tenant_id: str
    tenant_name: str
    provider_id: str
    plan: str = "rendexia"


class RendexiaOrgProvisionResponse(BaseModel):
    organization_id: int
    provider_id: str
    already_existed: bool


# ---------------------------------------------------------------------------
# Legacy organization-level persona settings (browser-authenticated surface)
# ---------------------------------------------------------------------------
# These remain a separate browser-authenticated surface; they are NOT a
# compiled sync source or runtime configuration.


class BusinessHourSlot(BaseModel):
    day: str
    open: str
    close: str


class BookingRules(BaseModel):
    max_advance_days: int = 60
    min_notice_hours: int = 2
    max_active_bookings_per_customer: int = 3
    require_confirmation: bool = True


class RendexiaAgentConfig(BaseModel):
    persona_name: str = "Assistant"
    persona_description: str | None = None
    languages: list[str] = Field(default_factory=lambda: ["fr"])
    timezone: str = "UTC"
    business_hours: list[BusinessHourSlot] = Field(default_factory=list)
    booking_rules: BookingRules = Field(default_factory=BookingRules)
    greeting_message: str | None = None
    system_prompt_override: str | None = None
    interaction_style: Literal["professional", "friendly", "formal"] | None = None
    escalation_policy: str | None = None
    is_active: bool = True
    custom_metadata: dict[str, Any] = Field(default_factory=dict)


class RendexiaAgentConfigResponse(BaseModel):
    config: RendexiaAgentConfig
    organization_id: int
    configured: bool
