"""Gateway-owned domain records."""

from ua_kernel.gateway_domain.delivery import (
    AttachmentRecord,
    DeliveryRecord,
    ScheduledTargetRecord,
)
from ua_kernel.gateway_domain.identity import (
    GatewayUserAppearanceRecord,
    GatewayUserChannelBindingRecord,
    GatewayUserLinkCodeRecord,
    GatewayUserRecord,
    GatewayUserTeamMembershipRecord,
    GatewayUserWebInviteRecord,
    GatewayUserWebTokenRecord,
)
from ua_kernel.gateway_domain.request_state import (
    PendingQueryRecord,
    PendingQueryStatus,
    RequestRecord,
)
from ua_kernel.gateway_domain.sessions import (
    SessionConversationListRecord,
    SessionConversationRecord,
    SessionListRecord,
    SessionRecord,
    SessionSearchRecord,
)

__all__ = [
    "AttachmentRecord",
    "DeliveryRecord",
    "GatewayUserAppearanceRecord",
    "GatewayUserChannelBindingRecord",
    "GatewayUserLinkCodeRecord",
    "GatewayUserRecord",
    "GatewayUserTeamMembershipRecord",
    "GatewayUserWebInviteRecord",
    "GatewayUserWebTokenRecord",
    "PendingQueryRecord",
    "PendingQueryStatus",
    "RequestRecord",
    "ScheduledTargetRecord",
    "SessionConversationListRecord",
    "SessionConversationRecord",
    "SessionListRecord",
    "SessionRecord",
    "SessionSearchRecord",
]
