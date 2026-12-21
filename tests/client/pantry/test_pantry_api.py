"""Mocked unit tests for the Pantry client: routes, payloads, OCS unwrapping."""

import httpx2
import pytest
from nextcloud_client.pantry import PantryClient

from tests.client.conftest import create_mock_response

pytestmark = pytest.mark.unit

API = "/ocs/v2.php/apps/pantry/api"


def _ocs(data):
    return {"ocs": {"meta": {"status": "ok", "statuscode": 200}, "data": data}}


def _client(mocker, data):
    mock_make_request = mocker.patch.object(
        PantryClient,
        "_make_request",
        return_value=create_mock_response(status_code=200, json_data=_ocs(data)),
    )
    client = PantryClient(mocker.AsyncMock(spec=httpx2.AsyncClient), "testuser")
    return client, mock_make_request


ITEM = {"id": 42, "listId": 3, "name": "milk", "quantity": "2 l", "done": False}


async def test_get_houses_unwraps_ocs_envelope(mocker):
    """Houses, lists and categories cap the page at 500; 1000 is a 500 error."""
    client, make_request = _client(mocker, [{"id": 1, "name": "Home"}])

    assert await client.get_houses() == [{"id": 1, "name": "Home"}]
    assert make_request.call_args.args == ("GET", f"{API}/houses")
    assert make_request.call_args.kwargs["params"] == {"limit": 500}


async def test_get_items_asks_for_the_largest_page(mocker):
    """The default page is 200 items; a long list must not be cut silently."""
    client, make_request = _client(mocker, [ITEM])

    await client.get_items(1, 3)

    assert make_request.call_args.args == ("GET", f"{API}/houses/1/lists/3/items")
    assert make_request.call_args.kwargs["params"] == {"limit": 1000}


async def test_add_item_omits_unset_optional_fields(mocker):
    client, make_request = _client(mocker, ITEM)

    await client.add_item(1, 3, name="milk")

    assert make_request.call_args.args == ("POST", f"{API}/houses/1/lists/3/items")
    assert make_request.call_args.kwargs["json"] == {"name": "milk"}


async def test_add_item_sends_the_fields_it_was_given(mocker):
    client, make_request = _client(mocker, ITEM)

    await client.add_item(
        1, 3, name="milk", quantity="2 l", category_id=5, description="bio"
    )

    assert make_request.call_args.kwargs["json"] == {
        "name": "milk",
        "quantity": "2 l",
        "categoryId": 5,
        "description": "bio",
    }


async def test_update_item_patches_only_the_given_fields(mocker):
    client, make_request = _client(mocker, ITEM)

    await client.update_item(1, 3, 42, {"quantity": "3"})

    assert make_request.call_args.args == (
        "PATCH",
        f"{API}/houses/1/lists/3/items/42",
    )
    assert make_request.call_args.kwargs["json"] == {"quantity": "3"}


async def test_set_item_done_sends_the_target_state(mocker):
    client, make_request = _client(mocker, {**ITEM, "done": True})

    item = await client.set_item_done(1, 3, 42, True)

    assert item["done"] is True
    assert make_request.call_args.args == (
        "POST",
        f"{API}/houses/1/lists/3/items/42/toggle",
    )
    assert make_request.call_args.kwargs["json"] == {"done": True}


async def test_delete_items_moves_them_to_the_trash(mocker):
    client, make_request = _client(
        mocker, {"success": True, "items": [ITEM], "skipped": [7]}
    )

    result = await client.delete_items(1, [42, 7])

    assert result["skipped"] == [7]
    assert make_request.call_args.args == ("POST", f"{API}/houses/1/items/batch/delete")
    assert make_request.call_args.kwargs["json"] == {
        "itemIds": [42, 7],
        "permanent": False,
    }


# --- Stores and shopping sessions ---

SESSION = {"id": 8, "houseId": 1, "activeStoreId": 4, "stores": []}
TRIP = f"{API}/houses/1/shopping/sessions/8"


async def test_get_stores_asks_for_the_largest_page(mocker):
    client, make_request = _client(mocker, [{"id": 4, "name": "Bonpreu"}])

    await client.get_stores(1)

    assert make_request.call_args.args == ("GET", f"{API}/houses/1/stores")
    assert make_request.call_args.kwargs["params"] == {"limit": 500}


async def test_get_current_session_is_global_and_may_be_null(mocker):
    client, make_request = _client(mocker, None)

    assert await client.get_current_session() is None
    assert make_request.call_args.args == ("GET", f"{API}/shopping/sessions/current")


async def test_start_session_sends_lists_and_stores_in_order(mocker):
    client, make_request = _client(mocker, SESSION)

    await client.start_session(1, [3], [5, 4], include_unassigned=False)

    assert make_request.call_args.args == ("POST", f"{API}/houses/1/shopping/sessions")
    assert make_request.call_args.kwargs["json"] == {
        "listIds": [3],
        "storeIds": [5, 4],
        "includeUnassigned": False,
        "allStores": False,
    }


@pytest.mark.parametrize(
    ("call", "method", "path", "body"),
    [
        (lambda c: c.advance_session(1, 8, 5), "POST", "/advance", {"storeId": 5}),
        (lambda c: c.get_session_items(1, 8), "GET", "/items", None),
        (lambda c: c.get_session_removed_items(1, 8), "GET", "/items/removed", None),
        (
            lambda c: c.set_session_item(1, 8, 42, "skip"),
            "POST",
            "/items/42/skip",
            None,
        ),
        (lambda c: c.get_session_review(1, 8), "GET", "/review", None),
        (lambda c: c.close_session(1, 8), "POST", "/close", None),
        (lambda c: c.abort_session(1, 8), "POST", "/abort", None),
        (
            lambda c: c.set_session_billed(1, 8, 12.5, "EUR"),
            "PATCH",
            "",
            {"billedTotal": 12.5, "billedCurrency": "EUR"},
        ),
        (
            lambda c: c.set_session_billed(1, 8, 12.5, "EUR", store_id=4),
            "PATCH",
            "/stores/4",
            {"billedTotal": 12.5, "billedCurrency": "EUR"},
        ),
    ],
)
async def test_session_routes(mocker, call, method, path, body):
    client, make_request = _client(mocker, SESSION)

    await call(client)

    assert make_request.call_args.args == (method, f"{TRIP}{path}")
    assert make_request.call_args.kwargs.get("json") == body


async def test_set_session_item_refuses_an_unknown_action(mocker):
    client, make_request = _client(mocker, SESSION)

    with pytest.raises(ValueError, match="Unknown shopping item action"):
        await client.set_session_item(1, 8, 42, "buy")
    make_request.assert_not_called()


# --- Inventories, links and list settings ---

INVENTORY = f"{API}/houses/1/inventories"


@pytest.mark.parametrize(
    ("call", "method", "path", "body"),
    [
        (lambda c: c.get_lists(1, kind="inventory"), "GET", INVENTORY, None),
        (
            lambda c: c.get_lists(1, archived=True),
            "GET",
            f"{API}/houses/1/lists/archive",
            None,
        ),
        (lambda c: c.get_labels(1), "GET", f"{API}/houses/1/labels", None),
        (
            lambda c: c.get_items(1, 7, kind="inventory"),
            "GET",
            f"{INVENTORY}/7/items",
            None,
        ),
        (lambda c: c.get_all_stock(1), "GET", f"{INVENTORY}/items", None),
        (
            lambda c: c.add_item(
                1, 7, name="eggs", fields={"target": "12"}, kind="inventory"
            ),
            "POST",
            f"{INVENTORY}/7/items",
            {"name": "eggs", "target": "12"},
        ),
        (
            lambda c: c.update_item(1, 7, 42, {"quantity": "3"}, kind="inventory"),
            "PATCH",
            f"{INVENTORY}/7/items/42",
            {"quantity": "3"},
        ),
        (
            lambda c: c.link_stock_item(1, 7, 42, 9),
            "POST",
            f"{INVENTORY}/7/items/42/link",
            {"targetItemId": 9},
        ),
        (
            lambda c: c.link_stock_item(1, 7, 42, None),
            "DELETE",
            f"{INVENTORY}/7/items/42/link",
            None,
        ),
        (
            lambda c: c.get_link_targets(1, 7, "milk"),
            "GET",
            f"{INVENTORY}/7/link-targets",
            None,
        ),
        (
            lambda c: c.move_items(1, [42], 3),
            "POST",
            f"{API}/houses/1/items/batch/move",
            {"itemIds": [42], "targetListId": 3},
        ),
        (
            lambda c: c.move_items(1, [42], 3, copy=True),
            "POST",
            f"{API}/houses/1/items/batch/copy",
            {"itemIds": [42], "targetListId": 3},
        ),
        (
            lambda c: c.set_item_image(1, 3, 42, 99),
            "POST",
            f"{API}/houses/1/lists/3/items/42/image/files",
            {"fileId": 99, "mode": "import"},
        ),
        (
            lambda c: c.set_item_image(1, 7, 42, None, kind="inventory"),
            "DELETE",
            f"{INVENTORY}/7/items/42/image",
            None,
        ),
        (
            lambda c: c.create_list(1, {"name": "Fridge"}, kind="inventory"),
            "POST",
            INVENTORY,
            {"name": "Fridge"},
        ),
        (
            lambda c: c.update_list(1, 3, {"name": "Food"}),
            "PATCH",
            f"{API}/houses/1/lists/3",
            {"name": "Food"},
        ),
        (
            lambda c: c.update_item_defaults(1, 3, {"category": {"mode": "none"}}),
            "PATCH",
            f"{API}/houses/1/lists/3/item-defaults",
            {"category": {"mode": "none"}},
        ),
        (
            lambda c: c.duplicate_list(1, 3, "Copy"),
            "POST",
            f"{API}/houses/1/lists/3/duplicate",
            {"name": "Copy"},
        ),
        (
            lambda c: c.archive_list(1, 7, kind="inventory"),
            "POST",
            f"{INVENTORY}/7/archive",
            None,
        ),
        (
            lambda c: c.archive_list(1, 3, archived=False),
            "POST",
            f"{API}/houses/1/lists/3/unarchive",
            None,
        ),
    ],
)
async def test_list_and_stock_routes(mocker, call, method, path, body):
    client, make_request = _client(mocker, ITEM)

    await call(client)

    assert make_request.call_args.args == (method, path)
    assert make_request.call_args.kwargs.get("json") == body
