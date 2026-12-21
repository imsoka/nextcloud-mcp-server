"""End-to-end coverage of the Pantry MCP tools against a real stack.

The tools do not create houses or lists, so the fixture makes them through the
client's raw OCS helper and deletes the house (and everything in it) after.
"""

import json
import logging
import uuid

import pytest
from mcp import ClientSession
from nextcloud_client import NextcloudClient

logger = logging.getLogger(__name__)
pytestmark = pytest.mark.integration


def _payload(result):
    assert result.is_error is False, f"MCP tool call failed: {result.content}"
    return json.loads(result.content[0].text)


@pytest.fixture
async def pantry_list(nc_client: NextcloudClient):
    """A fresh house with one checklist: ``(house_id, list_name)``."""
    suffix = uuid.uuid4().hex[:8]
    house = await nc_client.pantry._ocs(
        "POST", "/houses", json={"name": f"MCP Test House {suffix}"}
    )
    list_name = f"MCP Test List {suffix}"
    await nc_client.pantry._ocs(
        "POST", f"/houses/{house['id']}/lists", json={"name": list_name}
    )
    yield house["id"], list_name
    try:
        await nc_client.pantry._ocs("DELETE", f"/houses/{house['id']}")
    except Exception as e:
        logger.warning("Failed to clean up Pantry house %s: %s", house["id"], e)


async def test_mcp_pantry_shopping_round_trip(
    nc_mcp_client: ClientSession, pantry_list
):
    """Add items by list name, add them again, check one off, then remove it."""
    house_id, list_name = pantry_list
    where = {"house": str(house_id), "checklist": list_name.lower()}

    added = _payload(
        await nc_mcp_client.call_tool(
            "nc_pantry_add_items",
            {**where, "items": [{"name": "milk", "quantity": "2 l"}, {"name": "eggs"}]},
        )
    )
    assert [i["name"] for i in added["added"]] == ["milk", "eggs"]
    milk_id = added["added"][0]["id"]

    again = _payload(
        await nc_mcp_client.call_tool(
            "nc_pantry_add_items", {**where, "items": [{"name": "Milk"}]}
        )
    )
    assert (again["added"], [i["id"] for i in again["skipped"]]) == ([], [milk_id])

    checked = _payload(
        await nc_mcp_client.call_tool(
            "nc_pantry_check_items", {**where, "item_ids": [milk_id]}
        )
    )
    assert checked["items"][0]["done"] is True

    pending = _payload(await nc_mcp_client.call_tool("nc_pantry_get_items", where))
    assert [i["name"] for i in pending["items"]] == ["eggs"]

    reopened = _payload(
        await nc_mcp_client.call_tool(
            "nc_pantry_add_items", {**where, "items": [{"name": "milk"}]}
        )
    )
    assert [i["id"] for i in reopened["reopened"]] == [milk_id]

    removed = _payload(
        await nc_mcp_client.call_tool(
            "nc_pantry_remove_items", {"house": str(house_id), "item_ids": [milk_id]}
        )
    )
    assert removed["removed_ids"] == [milk_id]


async def test_mcp_pantry_unknown_checklist_lists_the_candidates(
    nc_mcp_client: ClientSession, pantry_list
):
    house_id, list_name = pantry_list

    result = await nc_mcp_client.call_tool(
        "nc_pantry_get_items", {"house": str(house_id), "checklist": "no such list"}
    )

    assert result.is_error is True
    assert list_name in result.content[0].text


@pytest.fixture
async def pantry_store(nc_client: NextcloudClient, pantry_list):
    """A store in the test house; aborts any trip the test leaves open."""
    house_id, _ = pantry_list
    store = await nc_client.pantry._ocs(
        "POST",
        f"/houses/{house_id}/stores",
        json={"name": "Bonpreu", "icon": "cart", "color": "#4caf50"},
    )
    yield store
    # One open trip per user across every house: a failed test must not leave
    # one behind for the next.
    try:
        session = await nc_client.pantry.get_current_session()
        if session:
            await nc_client.pantry.abort_session(session["houseId"], session["id"])
    except Exception as e:
        logger.warning("Failed to cancel a leftover Pantry shopping trip: %s", e)


async def test_mcp_pantry_shopping_mode_round_trip(
    nc_mcp_client: ClientSession, pantry_list, pantry_store
):
    """Start a trip at a store, check with a price, skip, review, close."""
    house_id, list_name = pantry_list
    where = {"house": str(house_id), "checklist": list_name}
    await nc_mcp_client.call_tool(
        "nc_pantry_add_items",
        {**where, "items": [{"name": "milk"}, {"name": "eggs"}, {"name": "salt"}]},
    )

    idle = _payload(
        await nc_mcp_client.call_tool("nc_pantry_shopping", {"house": str(house_id)})
    )
    assert idle["active"] is False
    assert [s["name"] for s in idle["stores"]] == ["Bonpreu"]

    started = _payload(
        await nc_mcp_client.call_tool(
            "nc_pantry_shopping",
            {"action": "start", "house": str(house_id), "stores": ["bonpreu"]},
        )
    )
    assert started["active_store"]["id"] == pantry_store["id"]
    # Items with no store are included by default.
    assert {i["name"] for i in started["to_buy"]} == {"milk", "eggs", "salt"}

    again = _payload(
        await nc_mcp_client.call_tool(
            "nc_pantry_shopping", {"action": "start", "house": str(house_id)}
        )
    )
    assert (again["resumed"], again["trip"]["id"]) == (True, started["trip"]["id"])

    marked = _payload(
        await nc_mcp_client.call_tool(
            "nc_pantry_shopping_mark",
            {"items": [{"item": "milk", "price": 1.2}, {"item": "eggs"}]},
        )
    )
    assert marked["priced"] and marked["price_store_id"] == pantry_store["id"]
    assert marked["remaining_count"] == 1

    skipped = _payload(
        await nc_mcp_client.call_tool(
            "nc_pantry_shopping_mark", {"items": [{"item": "salt"}], "action": "skip"}
        )
    )
    assert skipped["remaining_count"] == 0

    impulse = _payload(
        await nc_mcp_client.call_tool(
            "nc_pantry_shopping_mark",
            {"items": [{"item": "bread"}], "add_missing": True},
        )
    )
    assert len(impulse["added_ids"]) == 1 and impulse["not_found"] == []

    review = _payload(await nc_mcp_client.call_tool("nc_pantry_shopping_finish", {}))
    assert review["status"] == "open"
    assert review["grand_total"] == [{"currency": "EUR", "min": 1.2, "max": 1.2}]
    assert review["stores"][0]["no_price_count"] == 2  # eggs and bread

    closed = _payload(
        await nc_mcp_client.call_tool(
            "nc_pantry_shopping_finish",
            {"action": "close", "paid": [{"amount": 3.5}]},
        )
    )
    assert closed["status"] == "closed"

    pending = _payload(await nc_mcp_client.call_tool("nc_pantry_get_items", where))
    assert [i["name"] for i in pending["items"]] == ["salt"]


async def test_mcp_pantry_shopping_cancel_checks_nothing_off(
    nc_mcp_client: ClientSession, pantry_list, pantry_store
):
    house_id, list_name = pantry_list
    where = {"house": str(house_id), "checklist": list_name}
    await nc_mcp_client.call_tool(
        "nc_pantry_add_items", {**where, "items": [{"name": "milk"}]}
    )
    await nc_mcp_client.call_tool(
        "nc_pantry_shopping", {"action": "start", "house": str(house_id)}
    )
    await nc_mcp_client.call_tool(
        "nc_pantry_shopping_mark", {"items": [{"item": "milk"}]}
    )

    cancelled = _payload(
        await nc_mcp_client.call_tool("nc_pantry_shopping_finish", {"action": "cancel"})
    )

    assert cancelled["status"] == "cancelled"
    pending = _payload(await nc_mcp_client.call_tool("nc_pantry_get_items", where))
    assert [i["name"] for i in pending["items"]] == ["milk"]


async def test_mcp_pantry_stock_round_trip(nc_mcp_client: ClientSession, pantry_list):
    """Low stock lands on the shopping list, and buying it restocks."""
    house_id, list_name = pantry_list
    house = {"house": str(house_id)}

    async def call(tool: str, **arguments):
        return _payload(await nc_mcp_client.call_tool(tool, {**house, **arguments}))

    created = await call(
        "nc_pantry_manage_list",
        action="create",
        kind="inventory",
        name="Fridge",
        restock_checklist=list_name,
        item_defaults={"shelf_life_days": 5},
    )
    assert created["pantry_list"]["kind"] == "inventory"
    inventories = await call("nc_pantry_list_inventories")
    assert [i["name"] for i in inventories["inventories"]] == ["Fridge"]

    added = await call(
        "nc_pantry_add_stock_items",
        inventory="fridge",
        items=[
            {"name": "eggs", "target": "12 eggs"},
            {"name": "flour", "stock_mode": "level", "quantity": "1 kg"},
        ],
    )
    eggs = added["added"][0]
    assert (eggs["quantity"], eggs["stockStatus"]) == ("12 eggs", "ok")

    used = await call(
        "nc_pantry_adjust_stock",
        changes=[{"item": "eggs", "change": -8}, {"item": "flour", "change": -1}],
    )
    assert used["items"][0]["quantity"] == "4 eggs"
    assert len(used["not_changed"]) == 1  # flour is tracked by level

    short = await call("nc_pantry_get_stock", needs_restock=True)
    assert [i["name"] for i in short["items"]] == ["eggs"]
    assert short["items"][0]["stockLink"]["listName"] == list_name

    shopping = await call("nc_pantry_get_items", checklist=list_name)
    assert [(i["name"], i["quantity"]) for i in shopping["items"]] == [
        ("eggs", "8 eggs")
    ]
    await call(
        "nc_pantry_check_items",
        checklist=list_name,
        item_ids=[shopping["items"][0]["id"]],
    )
    full = await call("nc_pantry_get_stock", inventory="fridge")
    assert {i["name"]: i["quantity"] for i in full["items"]}["eggs"] == "12 eggs"

    dated = await call(
        "nc_pantry_update_stock_item",
        inventory="fridge",
        item_id=eggs["id"],
        expires_on="2030-01-02",
    )
    assert dated["item"]["expires_on"] == "2030-01-02"

    unlinked = await call(
        "nc_pantry_link_stock_item",
        inventory="fridge",
        item_id=eggs["id"],
        checklist_item=None,
    )
    assert unlinked["item"]["stockLink"] is None
    linked = await call(
        "nc_pantry_link_stock_item",
        inventory="fridge",
        item_id=eggs["id"],
        checklist_item="eggs",
    )
    assert linked["item"]["stockLink"]["itemId"] == shopping["items"][0]["id"]


async def test_mcp_pantry_list_settings_and_moving(
    nc_mcp_client: ClientSession, pantry_list
):
    house_id, list_name = pantry_list
    house = {"house": str(house_id)}

    async def call(tool: str, **arguments):
        return _payload(await nc_mcp_client.call_tool(tool, {**house, **arguments}))

    renamed = await call(
        "nc_pantry_manage_list",
        action="update",
        pantry_list=list_name,
        name="Weekly shop",
        item_defaults={"quantity": "1"},
    )
    assert renamed["pantry_list"]["name"] == "Weekly shop"
    assert renamed["pantry_list"]["itemDefaults"]["quantity"]["value"] == "1"

    added = await call(
        "nc_pantry_add_items", checklist="weekly shop", items=[{"name": "milk"}]
    )
    milk_id = added["added"][0]["id"]
    copy = await call(
        "nc_pantry_manage_list",
        action="duplicate",
        pantry_list="weekly shop",
        name="Other",
    )
    moved = await call("nc_pantry_move_items", item_ids=[milk_id], to="other")
    assert (moved["list_id"], moved["moved_ids"]) == (
        copy["pantry_list"]["id"],
        [milk_id],
    )

    archived = await call(
        "nc_pantry_manage_list", action="archive", pantry_list="other"
    )
    assert archived["pantry_list"]["archived"] is True
    back = await call("nc_pantry_manage_list", action="unarchive", pantry_list="other")
    assert back["pantry_list"]["archived"] is False
