"""Authenticated HTTP routes for the Access page (the access map).

Reads need the signed-in browser session; changes also need the write checks
every permission action uses (same origin, fetch metadata and the CSRF
header). The person is always the session's user; the browser chooses only
the view, the page offset and what to block. Removing access uses the access
Inbox's revoke route, the same one its notices use. Refusals from the access
service are written for people, so their text is shown as is.
"""

from __future__ import annotations

import asyncio
from typing import Any

from aiohttp import web

from access_control.data_folders import DataFolderRefused
from access_control.decisions import HandDownRefused
from assistant_gateway.application.access_map_ports import (
    ACCESS_MAP_VIEW_AGENTS,
    ACCESS_MAP_VIEWS,
    AccessBlockInput,
)
from assistant_gateway.file_sharing import share_view
from assistant_gateway.interactive_apps.website_handlers.access_inbox import SignedInAccessHandlers

# The access service's refusals, and invalid choices in the forms (a refused
# share, send or data folder is a ValueError subclass with a plain message).
REFUSALS = (HandDownRefused, DataFolderRefused, ValueError)
_MAX_OFFSET = 10_000_000
_MAX_HOURS_DIGITS = 9


def _offset(request: web.Request) -> int:
    text = str(request.query.get("offset") or "0").strip()
    if not text.isascii() or not text.isdigit() or len(text) > 9:
        raise web.HTTPBadRequest(text="The page offset must be a whole number.")
    value = int(text)
    if value > _MAX_OFFSET:
        raise web.HTTPBadRequest(text="The page offset is too large.")
    return value


def _hours(value: Any, *, error_text: str = "Choose how long the block lasts.") -> int | None:
    """How long a block or share lasts, in hours; None until someone removes it."""

    if value is None or value == "":
        return None
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError(error_text)
    text = str(value).strip()
    if not text.isascii() or not text.isdigit() or len(text) > _MAX_HOURS_DIGITS:
        raise ValueError(error_text)
    return int(text)


def _str_field(payload: dict[str, Any], key: str, *, default: str = "", strip: bool = False) -> str:
    value = payload.get(key)
    if value is None:
        return default
    if not isinstance(value, str):
        raise ValueError(f"Send {key} as text.")
    return value.strip() if strip else value


def _bool_field(payload: dict[str, Any], key: str, *, default: bool = False) -> bool:
    if key not in payload or payload[key] is None:
        return default
    value = payload[key]
    if not isinstance(value, bool):
        raise ValueError(f"Send {key} as true or false.")
    return value


class WebsiteAccessMapHandlers(SignedInAccessHandlers):
    refusal_event = "web_access_map_refused"

    @property
    def _map(self) -> Any:
        return self.application.access_inbox.access_map

    async def view(self, request: web.Request) -> web.Response:
        person_id = self._person(request, write=False)
        view = str(request.query.get("view") or ACCESS_MAP_VIEW_AGENTS).strip()
        if view not in ACCESS_MAP_VIEWS:
            raise web.HTTPBadRequest(text=f"Choose one of the views: {', '.join(ACCESS_MAP_VIEWS)}.")
        payload = await self._map.view(
            person_id,
            view=view,
            offset=_offset(request),
            agent=str(request.query.get("agent") or "").strip(),
        )
        return self.operations._permission_json_response({"status": "ok", **payload})

    async def tool_operations(self, request: web.Request) -> web.Response:
        person_id = self._person(request, write=False)
        tool_id = str(request.match_info.get("tool_id") or "").strip()
        try:
            payload = await self._map.tool_operations(person_id, tool_id, offset=_offset(request))
        except REFUSALS as exc:
            return self._refused(exc, action="tool_operations", person_id=person_id)
        return self.operations._permission_json_response({"status": "ok", **payload})

    async def block(self, request: web.Request) -> web.Response:
        person_id = self._person(request, write=True)
        payload = await self.operations._json_payload(request)
        try:
            block = AccessBlockInput(
                subject_kind=_str_field(payload, "subject_kind", strip=True),
                subject=_str_field(payload, "subject"),
                tool_id=_str_field(payload, "tool_id"),
                operation=_str_field(payload, "operation"),
                reason=_str_field(payload, "reason")[:2000],
                hours=_hours(payload.get("hours")),
            )
            result = await self._map.block(person_id, block)
        except REFUSALS as exc:
            return self._refused(exc, action="block", person_id=person_id)
        return self.operations._permission_json_response({"status": "ok", **result})

    async def unblock(self, request: web.Request) -> web.Response:
        person_id = self._person(request, write=True)
        block_id = str(request.match_info.get("block_id") or "").strip()
        try:
            result = await self._map.unblock(person_id, block_id)
        except REFUSALS as exc:
            return self._refused(exc, action="unblock", person_id=person_id)
        return self.operations._permission_json_response({"status": "ok", **result})

    # -- files: shares, sending, data folders (decisions D15 and D16) -------------------

    @property
    def _sharing(self) -> Any:
        return self.application.access_inbox.file_sharing

    async def _change(self, request: web.Request, action: str, call: Any) -> web.Response:
        person_id = self._person(request, write=True)
        payload = await self.operations._json_payload(request)
        try:
            result = await call(person_id, payload)
        except REFUSALS as exc:
            return self._refused(exc, action=action, person_id=person_id)
        return self.operations._permission_json_response({"status": "ok", **result})

    async def set_starter_profile(self, request: web.Request) -> web.Response:
        """TeamLead's standing access for the signed-in person's own work."""

        async def call(person_id: str, payload: dict) -> dict:
            return await self._map.set_starter_profile(person_id, _str_field(payload, "profile"))

        return await self._change(request, "starter_profile", call)

    async def set_history_cleanup(self, request: web.Request) -> web.Response:
        """Whether TeamLead may clean up the signed-in person's own history without asking each time."""

        async def call(person_id: str, payload: dict) -> dict:
            on = payload.get("on")
            if not isinstance(on, bool):
                raise ValueError("Send on as true or false.")
            return await self._map.set_history_cleanup(person_id, on)

        return await self._change(request, "history_cleanup", call)

    # -- the Knowledge page's advance-approval switch (fn:knowledge_publish) -------------

    async def knowledge_advance_approval(self, request: web.Request) -> web.Response:
        """Whether agents working for the signed-in person publish team pages without a proposal."""

        person_id = self._person(request, write=False)
        state = await self.application.access_inbox.knowledge_approval.state(person_id)
        return self.operations._permission_json_response({"status": "ok", "advance_approval": state})

    async def set_knowledge_advance_approval(self, request: web.Request) -> web.Response:
        async def call(person_id: str, payload: dict) -> dict:
            on = payload.get("on")
            if not isinstance(on, bool):
                raise ValueError("Send on as true or false.")
            return await self.application.access_inbox.knowledge_approval.set(person_id, on)

        return await self._change(request, "knowledge_advance_approval", call)

    async def stop_sharing(self, request: web.Request) -> web.Response:
        share_id = str(request.match_info.get("share_id") or "").strip()
        return await self._change(request, "stop_sharing", lambda person_id, _payload: self._map.stop_sharing(person_id, share_id))

    async def add_data_folder(self, request: web.Request) -> web.Response:
        async def call(person_id: str, payload: dict) -> dict:
            return await self._map.add_data_folder(
                person_id,
                _str_field(payload, "name", strip=True),
                _str_field(payload, "path", strip=True),
                writable=_bool_field(payload, "writable", default=False),
            )

        return await self._change(request, "add_data_folder", call)

    async def remove_data_folder(self, request: web.Request) -> web.Response:
        name = str(request.match_info.get("name") or "").strip()
        return await self._change(request, "remove_data_folder", lambda person_id, _payload: self._map.remove_data_folder(person_id, name))

    async def team_people(self, request: web.Request) -> web.Response:
        """Team members to share or send to (names only; never their folders)."""

        person_id = self._person(request, write=False)

        def _load() -> Any:
            self._sharing.acting(person_id)
            return self._sharing.team_people()

        try:
            people = await asyncio.to_thread(_load)
        except REFUSALS as exc:
            return self._refused(exc, action="team_people", person_id=person_id)
        return self.operations._permission_json_response(
            {"status": "ok", "people": [{"person_id": pid, "name": name} for pid, name in people if pid != person_id]}
        )

    async def share(self, request: web.Request) -> web.Response:
        async def call(person_id: str, payload: dict) -> dict:
            hours = _hours(payload.get("hours"), error_text="Choose how long the share lasts.")
            grant = await asyncio.to_thread(
                self._sharing.share,
                person_id,
                _str_field(payload, "path"),
                _str_field(payload, "person"),
                _str_field(payload, "level", default="read") or "read",
                hours=hours,
            )
            view = share_view(grant, self._sharing.display_name)
            return {"share": view, "message": f"Shared {view['item']} with {view['person']} ({view['level_words']})."}

        return await self._change(request, "share", call)

    async def send(self, request: web.Request) -> web.Response:
        async def call(person_id: str, payload: dict) -> dict:
            message = await asyncio.to_thread(
                self._sharing.send,
                person_id,
                _str_field(payload, "path"),
                _str_field(payload, "to"),
                move=_bool_field(payload, "move", default=False),
            )
            return {"message": message}

        return await self._change(request, "send", call)


__all__ = ["WebsiteAccessMapHandlers"]
