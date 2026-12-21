"""Client for the Nextcloud Pantry app (``pantry``).

Covers houses, checklists, inventories (stock), their items, categories,
labels, stores and shopping sessions (shopping mode). Templates, photos and
notes are deliberately not wrapped yet.

See https://github.com/chenasraf/nextcloud-pantry (``openapi.json``).
"""

import logging
from typing import Any, Literal

from .base import BaseNextcloudClient
from .ocs import OCS_REQUEST_HEADERS

logger = logging.getLogger(__name__)

#: The largest page each route accepts. Pantry answers 500 above it.
MAX_PAGE = 500  # houses, lists, inventories, categories...: int<1, 500>
MAX_ITEMS = 1000  # checklist and inventory items: int<1, 1000>
MAX_LINK_TARGETS = 200  # link targets: int<1, 200>

#: Checklists and inventories are both lists to Pantry: they share one ID space
#: and mirror each other's routes under a different path segment.
ListKind = Literal["checklist", "inventory"]
_SEGMENT: dict[ListKind, str] = {"checklist": "lists", "inventory": "inventories"}


def _lists_path(house_id: int, kind: ListKind) -> str:
    return f"/houses/{house_id}/{_SEGMENT[kind]}"


class PantryClient(BaseNextcloudClient):
    """Client for Nextcloud Pantry app operations."""

    app_name = "pantry"

    API_BASE = "/ocs/v2.php/apps/pantry/api"

    # Own copy -- see the note in GroupsClient.
    _OCS_HEADERS: dict[str, str] = dict(OCS_REQUEST_HEADERS)

    async def _ocs(self, method: str, path: str, **kwargs: Any) -> Any:
        """Issue an OCS request and hand back ``ocs.data``.

        ``/ocs/v2.php`` mirrors the OCS status onto the HTTP status, which
        ``_make_request`` already raises on, so unwrapping is all that is left.
        """
        response = await self._make_request(
            method, f"{self.API_BASE}{path}", headers=self._OCS_HEADERS, **kwargs
        )
        if not response.content:
            return None
        return response.json()["ocs"]["data"]

    # --- Houses ---

    async def get_houses(self) -> list[dict[str, Any]]:
        """Get every house the user is a member of."""
        return await self._ocs("GET", "/houses", params={"limit": MAX_PAGE})

    # --- Checklists and inventories ---

    async def get_lists(
        self, house_id: int, kind: ListKind = "checklist", archived: bool = False
    ) -> list[dict[str, Any]]:
        """Get the active lists of a house, or its archived ones."""
        path = _lists_path(house_id, kind)
        return await self._ocs(
            "GET",
            f"{path}/archive" if archived else path,
            params={"limit": MAX_PAGE},
        )

    async def create_list(
        self, house_id: int, fields: dict[str, Any], kind: ListKind = "checklist"
    ) -> dict[str, Any]:
        """Create a list. ``fields`` needs ``name``."""
        return await self._ocs("POST", _lists_path(house_id, kind), json=fields)

    async def update_list(
        self,
        house_id: int,
        list_id: int,
        fields: dict[str, Any],
        kind: ListKind = "checklist",
    ) -> dict[str, Any]:
        """Update a list's settings. Only the keys present are changed."""
        return await self._ocs(
            "PATCH", f"{_lists_path(house_id, kind)}/{list_id}", json=fields
        )

    async def update_item_defaults(
        self,
        house_id: int,
        list_id: int,
        defaults: dict[str, dict[str, Any]],
        kind: ListKind = "checklist",
    ) -> dict[str, Any]:
        """Update what new items start with, as ``{key: {"mode", "value"}}``."""
        return await self._ocs(
            "PATCH",
            f"{_lists_path(house_id, kind)}/{list_id}/item-defaults",
            json=defaults,
        )

    async def duplicate_list(
        self, house_id: int, list_id: int, name: str, kind: ListKind = "checklist"
    ) -> dict[str, Any]:
        """Copy a list and its items into a new list called ``name``."""
        return await self._ocs(
            "POST",
            f"{_lists_path(house_id, kind)}/{list_id}/duplicate",
            json={"name": name},
        )

    async def archive_list(
        self,
        house_id: int,
        list_id: int,
        archived: bool = True,
        kind: ListKind = "checklist",
    ) -> dict[str, Any]:
        """Archive a list, or bring it back from the archive."""
        action = "archive" if archived else "unarchive"
        return await self._ocs(
            "POST", f"{_lists_path(house_id, kind)}/{list_id}/{action}"
        )

    # --- Categories and labels ---

    async def get_categories(self, house_id: int) -> list[dict[str, Any]]:
        """Get the item categories of a house."""
        return await self._ocs(
            "GET", f"/houses/{house_id}/categories", params={"limit": MAX_PAGE}
        )

    async def get_labels(self, house_id: int) -> list[dict[str, Any]]:
        """Get the item labels of a house."""
        return await self._ocs(
            "GET", f"/houses/{house_id}/labels", params={"limit": MAX_PAGE}
        )

    # --- Items ---

    async def get_items(
        self, house_id: int, list_id: int, kind: ListKind = "checklist"
    ) -> list[dict[str, Any]]:
        """Get the items of a list, done ones included.

        shortcut: one page of ``MAX_ITEMS`` items; page with ``offset`` if a real
        list ever grows past it.
        """
        return await self._ocs(
            "GET",
            f"{_lists_path(house_id, kind)}/{list_id}/items",
            params={"limit": MAX_ITEMS},
        )

    async def get_all_stock(self, house_id: int) -> list[dict[str, Any]]:
        """Get the items of every inventory in a house (Pantry 0.39+)."""
        return await self._ocs(
            "GET",
            f"/houses/{house_id}/inventories/items",
            params={"limit": MAX_ITEMS},
        )

    async def add_item(
        self,
        house_id: int,
        list_id: int,
        name: str,
        quantity: str | None = None,
        category_id: int | None = None,
        description: str | None = None,
        fields: dict[str, Any] | None = None,
        kind: ListKind = "checklist",
    ) -> dict[str, Any]:
        """Add an item to a list.

        Args:
            fields: Any other Pantry field names to send (``storeIds``,
                ``labelIds``, ``target``, ...).

        Raises:
            HTTPStatusError: 404 if the house or list is missing, 403 without
                permission to add items.
        """
        payload: dict[str, Any] = {**(fields or {}), "name": name}
        if quantity is not None:
            payload["quantity"] = quantity
        if category_id is not None:
            payload["categoryId"] = category_id
        if description is not None:
            payload["description"] = description
        return await self._ocs(
            "POST", f"{_lists_path(house_id, kind)}/{list_id}/items", json=payload
        )

    async def update_item(
        self,
        house_id: int,
        list_id: int,
        item_id: int,
        fields: dict[str, Any],
        kind: ListKind = "checklist",
    ) -> dict[str, Any]:
        """Update an item's fields.

        Args:
            fields: Pantry field names (``name``, ``quantity``, ``categoryId``,
                ``description``, ...). Only the keys present are changed.
        """
        return await self._ocs(
            "PATCH",
            f"{_lists_path(house_id, kind)}/{list_id}/items/{item_id}",
            json=fields,
        )

    async def set_item_image(
        self,
        house_id: int,
        list_id: int,
        item_id: int,
        file_id: int | None,
        kind: ListKind = "checklist",
    ) -> dict[str, Any]:
        """Copy an image from the user's files onto an item, or clear it (``None``)."""
        path = f"{_lists_path(house_id, kind)}/{list_id}/items/{item_id}/image"
        if file_id is None:
            return await self._ocs("DELETE", path)
        return await self._ocs(
            "POST", f"{path}/files", json={"fileId": file_id, "mode": "import"}
        )

    async def set_item_done(
        self, house_id: int, list_id: int, item_id: int, done: bool
    ) -> dict[str, Any]:
        """Toggle an item towards ``done``.

        Pantry 0.39 and later honour ``done`` as the target state. Older
        versions ignore it and always flip, so call this only for an item whose
        current state differs from ``done``.
        """
        return await self._ocs(
            "POST",
            f"/houses/{house_id}/lists/{list_id}/items/{item_id}/toggle",
            json={"done": done},
        )

    async def delete_items(self, house_id: int, item_ids: list[int]) -> dict[str, Any]:
        """Move several items to the house trash, where they can be restored."""
        return await self._ocs(
            "POST",
            f"/houses/{house_id}/items/batch/delete",
            json={"itemIds": item_ids, "permanent": False},
        )

    async def move_items(
        self, house_id: int, item_ids: list[int], list_id: int, copy: bool = False
    ) -> dict[str, Any]:
        """Move or copy items to a list of either kind."""
        return await self._ocs(
            "POST",
            f"/houses/{house_id}/items/batch/{'copy' if copy else 'move'}",
            json={"itemIds": item_ids, "targetListId": list_id},
        )

    # --- Stock links: the checklist item that restocks an inventory item ---

    async def get_link_targets(
        self, house_id: int, list_id: int, search: str | None = None
    ) -> list[dict[str, Any]]:
        """Get the checklist items an inventory's items can be linked to.

        Leaves out those the inventory already links to.
        """
        params: dict[str, Any] = {"limit": MAX_LINK_TARGETS}
        if search:
            params["search"] = search
        return await self._ocs(
            "GET",
            f"/houses/{house_id}/inventories/{list_id}/link-targets",
            params=params,
        )

    async def link_stock_item(
        self, house_id: int, list_id: int, item_id: int, target_item_id: int | None
    ) -> dict[str, Any]:
        """Link an inventory item to a checklist item, or unlink it (``None``).

        Unlinking also turns off linking by name, so it stays unlinked.
        """
        path = f"/houses/{house_id}/inventories/{list_id}/items/{item_id}/link"
        if target_item_id is None:
            return await self._ocs("DELETE", path)
        return await self._ocs("POST", path, json={"targetItemId": target_item_id})

    # --- Stores ---

    async def get_stores(self, house_id: int) -> list[dict[str, Any]]:
        """Get the stores of a house, in the house's own order."""
        return await self._ocs(
            "GET", f"/houses/{house_id}/stores", params={"limit": MAX_PAGE}
        )

    # --- Shopping sessions (shopping mode) ---
    #
    # A user has at most one live session, across every house. Items checked
    # on a session are only checked off their checklist when it is closed.

    def _session(self, house_id: int, session_id: int) -> str:
        return f"/houses/{house_id}/shopping/sessions/{session_id}"

    async def get_current_session(self) -> dict[str, Any] | None:
        """Get the user's live shopping session, in any house, or ``None``."""
        return await self._ocs("GET", "/shopping/sessions/current")

    async def start_session(
        self,
        house_id: int,
        list_ids: list[int],
        store_ids: list[int],
        include_unassigned: bool = True,
        all_stores: bool = False,
    ) -> dict[str, Any]:
        """Start a shopping session over ``list_ids``, visiting ``store_ids`` in order.

        Raises:
            HTTPStatusError: 409 when the user already has a live session. Its
                body carries that session, so the caller can offer to resume it.
        """
        return await self._ocs(
            "POST",
            f"/houses/{house_id}/shopping/sessions",
            json={
                "listIds": list_ids,
                "storeIds": store_ids,
                "includeUnassigned": include_unassigned,
                "allStores": all_stores,
            },
        )

    async def advance_session(
        self, house_id: int, session_id: int, store_id: int
    ) -> dict[str, Any]:
        """Make ``store_id``, one of the session's stores, the active one."""
        return await self._ocs(
            "POST",
            f"{self._session(house_id, session_id)}/advance",
            json={"storeId": store_id},
        )

    async def get_session_items(
        self, house_id: int, session_id: int
    ) -> list[dict[str, Any]]:
        """Get what is still to buy: unchecked items narrowed to the active store."""
        return await self._ocs("GET", f"{self._session(house_id, session_id)}/items")

    async def get_session_removed_items(
        self, house_id: int, session_id: int
    ) -> list[dict[str, Any]]:
        """Get the items skipped on this session (still on their checklist)."""
        return await self._ocs(
            "GET", f"{self._session(house_id, session_id)}/items/removed"
        )

    async def set_session_item(
        self, house_id: int, session_id: int, item_id: int, action: str
    ) -> dict[str, Any]:
        """Check, uncheck, skip or unskip an item on the session.

        Args:
            action: ``check``, ``uncheck``, ``skip`` or ``unskip``.
        """
        if action not in ("check", "uncheck", "skip", "unskip"):
            raise ValueError(f"Unknown shopping item action: {action!r}")
        return await self._ocs(
            "POST", f"{self._session(house_id, session_id)}/items/{item_id}/{action}"
        )

    async def get_session_review(
        self, house_id: int, session_id: int
    ) -> dict[str, Any]:
        """Get the items checked per store, with estimated totals per currency."""
        return await self._ocs("GET", f"{self._session(house_id, session_id)}/review")

    async def set_session_billed(
        self,
        house_id: int,
        session_id: int,
        total: float,
        currency: str,
        store_id: int | None = None,
    ) -> dict[str, Any]:
        """Record what was actually paid, at one store or for the whole session."""
        path = self._session(house_id, session_id)
        if store_id is not None:
            path = f"{path}/stores/{store_id}"
        return await self._ocs(
            "PATCH", path, json={"billedTotal": total, "billedCurrency": currency}
        )

    async def close_session(self, house_id: int, session_id: int) -> dict[str, Any]:
        """Finish the session, checking off its lists every item checked on it.

        Raises:
            HTTPStatusError: 409 when the session was already closed.
        """
        # No body: ``putAway`` (inventories) defaults to an empty list.
        return await self._ocs("POST", f"{self._session(house_id, session_id)}/close")

    async def abort_session(self, house_id: int, session_id: int) -> dict[str, Any]:
        """Cancel the session without checking anything off (Pantry 0.39+).

        Raises:
            HTTPStatusError: 409 when the session had already ended.
        """
        return await self._ocs("POST", f"{self._session(house_id, session_id)}/abort")
