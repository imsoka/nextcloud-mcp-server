"""Unit tests for the Pantry tools: name resolution, de-duplication, toggling,
prices and shopping mode."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx2
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st
from mcp.server.mcpserver import MCPServer
from mcp.shared.exceptions import MCPError

from nextcloud_mcp_server.models.pantry import (
    PantryItemInput,
    ShoppingMarkInput,
    ShoppingPaidInput,
)
from nextcloud_mcp_server.server.pantry import (
    configure_pantry_tools,
    ingredient_to_item,
    pick,
    with_price,
)

pytestmark = pytest.mark.unit

MODULE = "nextcloud_mcp_server.server.pantry"
CTX = SimpleNamespace()

HOME = {"id": 1, "name": "Home"}
GROCERIES = {"id": 3, "houseId": 1, "name": "Groceries"}


def _item(item_id: int, name: str, done: bool = False, **fields) -> dict:
    return {"id": item_id, "listId": 3, "name": name, "done": done, **fields}


@pytest.fixture
def pantry(mocker):
    fake = SimpleNamespace(pantry=AsyncMock())
    fake.pantry.get_houses.return_value = [HOME]
    fake.pantry.get_lists.return_value = [GROCERIES]
    fake.pantry.get_items.return_value = []
    mocker.patch(
        "nextcloud_mcp_server.auth.scope_authorization.get_settings",
        return_value=SimpleNamespace(enable_login_flow=False),
    )
    mocker.patch(f"{MODULE}.get_client", AsyncMock(return_value=fake))
    return fake.pantry


@pytest.fixture
def tools() -> SimpleNamespace:
    mcp = MCPServer(name="test-pantry-tools")
    configure_pantry_tools(mcp)
    return SimpleNamespace(**{t.name: t.fn for t in mcp._tool_manager.list_tools()})


# --- pick ---

OPTIONS = [{"id": 1, "name": "Casa"}, {"id": 2, "name": "Casa playa"}]


def test_pick_prefers_an_exact_name_over_a_partial_one():
    assert pick("house", "casa", OPTIONS)["id"] == 1


def test_pick_ignores_accents_and_case():
    options = [{"id": 5, "name": "Frutería"}, {"id": 6, "name": "Panadería Sol"}]

    assert pick("store", "FRUTERIA", options)["id"] == 5
    assert pick("store", "panaderia", options)["id"] == 6


def test_pick_keeps_accents_when_they_are_all_that_tells_names_apart():
    """Found by the property below: folding accents made "A" ambiguous."""
    options = [{"id": 1, "name": "A"}, {"id": 2, "name": "À"}]

    assert pick("list", "à", options)["id"] == 2
    assert pick("list", "a", options)["id"] == 1


def test_pick_takes_an_id():
    assert pick("house", "2", OPTIONS)["id"] == 2


def test_pick_takes_a_unique_partial_name():
    assert pick("house", "playa", OPTIONS)["id"] == 2


def test_pick_refuses_an_ambiguous_name_and_lists_the_candidates():
    options = [{"id": 1, "name": "Casa norte"}, {"id": 2, "name": "Casa sur"}]
    with pytest.raises(MCPError, match="'Casa norte' \\(id 1\\).*'Casa sur'"):
        pick("house", "casa", options)


def test_pick_refuses_an_unknown_name_and_lists_what_exists():
    with pytest.raises(MCPError, match="No house matches 'piso'.*'Casa'"):
        pick("house", "piso", OPTIONS)


@given(
    names=st.lists(
        st.text(st.characters(codec="utf-8", categories=["L"]), min_size=1),
        min_size=1,
        max_size=6,
        unique_by=str.casefold,
    ),
    data=st.data(),
)
def test_pick_finds_every_option_by_its_own_name_in_any_case(names, data):
    options = [{"id": i + 10, "name": n} for i, n in enumerate(names)]
    target = data.draw(st.sampled_from(options))
    query = target["name"].upper()
    # Upper-casing is not always reversible under casefold ("ı" -> "I").
    assume(query.casefold() == target["name"].casefold())

    assert pick("list", query, options) is target


# --- house resolution ---


async def test_single_house_is_used_when_none_is_named(pantry, tools):
    await tools.nc_pantry_list_lists(ctx=CTX)

    pantry.get_lists.assert_awaited_once_with(1)


async def test_several_houses_and_none_named_asks_which(pantry, tools):
    pantry.get_houses.return_value = [HOME, {"id": 2, "name": "Beach"}]

    with pytest.raises(MCPError, match="Say which house"):
        await tools.nc_pantry_list_lists(ctx=CTX)


# --- get_items ---


async def test_get_items_hides_done_items_unless_asked(pantry, tools):
    pantry.get_items.return_value = [_item(1, "milk"), _item(2, "eggs", done=True)]

    pending = await tools.nc_pantry_get_items("groceries", ctx=CTX)
    everything = await tools.nc_pantry_get_items(
        "groceries", include_done=True, ctx=CTX
    )

    assert [i.name for i in pending.items] == ["milk"]
    assert everything.total_count == 2


# --- add_items ---


async def test_add_items_skips_pending_reopens_done_and_adds_new(pantry, tools):
    pantry.get_items.return_value = [_item(1, "Milk"), _item(2, "eggs", done=True)]
    pantry.set_item_done.return_value = _item(2, "eggs", quantity="12")
    pantry.add_item.return_value = _item(9, "bread")

    result = await tools.nc_pantry_add_items(
        "Groceries",
        [
            PantryItemInput(name="milk"),
            PantryItemInput(name="Eggs", quantity="12"),
            PantryItemInput(name="bread"),
            PantryItemInput(name="BREAD"),
        ],
        ctx=CTX,
    )

    assert [i.id for i in result.skipped] == [1, 9]
    assert [i.id for i in result.reopened] == [2]
    assert [i.id for i in result.added] == [9]
    pantry.update_item.assert_awaited_once_with(1, 3, 2, {"quantity": "12"})
    pantry.set_item_done.assert_awaited_once_with(1, 3, 2, False)
    pantry.add_item.assert_awaited_once()


async def test_add_items_resolves_a_category_name_once(pantry, tools):
    pantry.get_categories.return_value = [{"id": 5, "name": "Dairy"}]
    pantry.add_item.side_effect = [_item(9, "milk"), _item(10, "cheese")]

    await tools.nc_pantry_add_items(
        "Groceries",
        [
            PantryItemInput(name="milk", category="dairy"),
            PantryItemInput(name="cheese", category="Dairy"),
        ],
        ctx=CTX,
    )

    pantry.get_categories.assert_awaited_once_with(1)
    assert [c.kwargs["category_id"] for c in pantry.add_item.await_args_list] == [5, 5]


# --- update_item ---


async def test_update_item_clears_the_category_with_an_empty_string(pantry, tools):
    pantry.update_item.return_value = _item(2, "eggs")

    await tools.nc_pantry_update_item("Groceries", 2, category="", ctx=CTX)

    pantry.update_item.assert_awaited_once_with(1, 3, 2, {"categoryId": 0})


async def test_update_item_without_fields_is_refused(pantry, tools):
    with pytest.raises(MCPError, match="No fields"):
        await tools.nc_pantry_update_item("Groceries", 2, ctx=CTX)


# --- check_items ---


async def test_check_items_toggles_only_items_in_the_other_state(pantry, tools):
    """Pantry < 0.39 flips on every toggle, so an item already done is left be."""
    pantry.get_items.return_value = [_item(1, "milk"), _item(2, "eggs", done=True)]
    pantry.set_item_done.return_value = _item(1, "milk", done=True)

    result = await tools.nc_pantry_check_items("Groceries", [1, 2, 99], ctx=CTX)

    pantry.set_item_done.assert_awaited_once_with(1, 3, 1, True)
    assert [(i.id, i.done) for i in result.items] == [(1, True), (2, True)]
    assert result.skipped_ids == [99]


# --- remove_items ---


async def test_remove_items_reports_what_pantry_skipped(pantry, tools):
    pantry.delete_items.return_value = {
        "success": True,
        # What Pantry really sends: batch delete never fills `items`.
        "items": [],
        "skipped": [99],
    }

    result = await tools.nc_pantry_remove_items([1, 99], ctx=CTX)

    pantry.delete_items.assert_awaited_once_with(1, [1, 99])
    assert (result.removed_ids, result.skipped_ids) == ([1], [99])


# --- recipe ingredients ---


@pytest.mark.parametrize(
    ("line", "factor", "name", "quantity"),
    [
        ("200 g de harina", 1, "harina", "200 g"),
        ("200g flour", 2, "flour", "400 g"),
        ("1 1/2 cups milk", 2, "milk", "3 cups"),
        ("½ cucharadita de sal", 2, "sal", "1 cucharadita"),
        ("1,5 l leche", 0.5, "leche", "0.75 l"),
        ("3 huevos", 1, "huevos", "3"),
        ("2 sprigs thyme", 1, "sprigs thyme", "2"),
        ("sal al gusto", 3, "sal al gusto", None),
    ],
)
def test_ingredient_lines_split_and_scale(line, factor, name, quantity):
    item = ingredient_to_item(line, factor, "From: Crêpes")

    assert (item.name, item.quantity, item.description) == (
        name,
        quantity,
        "From: Crêpes",
    )


@given(
    amount=st.integers(min_value=1, max_value=999),
    unit=st.sampled_from(["g", "kg", "ml", "cups", "tazas"]),
    name=st.from_regex(r"[a-zñ]+( [a-zñ]+)?", fullmatch=True),
    factor=st.sampled_from([0.5, 1, 2, 3]),
)
def test_scaled_ingredient_keeps_name_and_unit(amount, unit, name, factor):
    assume(name.split()[0] not in {"de", "of"})

    item = ingredient_to_item(f"{amount} {unit} {name}", factor, "")

    assert item.name == name
    assert item.quantity == f"{round(amount * factor, 2):g} {unit}"


async def test_recipe_ingredients_are_scaled_to_the_servings_asked(
    pantry, tools, mocker
):
    cookbook = AsyncMock()
    cookbook.get_recipe.return_value = {
        "name": "Crêpes",
        "recipeYield": "4 servings",
        "recipeIngredient": ["250 g flour", "4 eggs", ""],
    }
    mocker.patch(
        f"{MODULE}.get_client",
        AsyncMock(return_value=SimpleNamespace(pantry=pantry, cookbook=cookbook)),
    )
    pantry.add_item.side_effect = [_item(9, "flour"), _item(10, "eggs")]

    await tools.nc_pantry_add_recipe_ingredients(7, "Groceries", servings=2, ctx=CTX)

    sent = [
        (c.kwargs["name"], c.kwargs["quantity"])
        for c in pantry.add_item.await_args_list
    ]
    assert sent == [("flour", "125 g"), ("eggs", "2")]
    assert pantry.add_item.await_args_list[0].kwargs["description"] == "From: Crêpes"


# --- prices ---


def _price(store_id: int | None, amount: float, currency: str = "EUR") -> dict:
    return {
        "storeId": store_id,
        "priceType": "set",
        "priceMin": amount,
        "priceMax": None,
        "priceCurrency": currency,
    }


@st.composite
def price_lists(draw) -> tuple[list[dict], int | None]:
    """An item's prices (one per store at most) and the store to set one for."""
    stores = draw(st.lists(st.none() | st.integers(1, 9), unique=True, max_size=5))
    prices = [_price(s, draw(st.floats(0, 100, allow_nan=False))) for s in stores]
    return prices, draw(st.none() | st.integers(1, 9))


@given(case=price_lists(), amount=st.floats(0, 100, allow_nan=False))
def test_with_price_sets_one_store_and_keeps_the_others(case, amount):
    prices, store_id = case

    result = with_price(prices, store_id, amount, "eur")

    assert [p for p in result if p["storeId"] == store_id] == [_price(store_id, amount)]
    assert [p for p in result if p["storeId"] != store_id] == [
        p for p in prices if p["storeId"] != store_id
    ]


async def test_update_item_sets_a_store_price_keeping_the_rest(pantry, tools):
    pantry.get_stores.return_value = [{"id": 4, "name": "Bonpreu"}]
    pantry.get_items.return_value = [
        _item(2, "milk", prices=[_price(None, 1.0), _price(4, 1.1)])
    ]
    pantry.update_item.return_value = _item(2, "milk")

    await tools.nc_pantry_update_item(
        "Groceries", 2, price=1.25, store="bonpreu", ctx=CTX
    )

    pantry.update_item.assert_awaited_once_with(
        1, 3, 2, {"prices": [_price(None, 1.0), _price(4, 1.25)]}
    )


async def test_update_item_refuses_a_currency_without_a_price(pantry, tools):
    with pytest.raises(MCPError, match="only go with price"):
        await tools.nc_pantry_update_item("Groceries", 2, currency="USD", ctx=CTX)


# --- shopping mode ---

BONPREU = {"id": 4, "name": "Bonpreu"}
FRUITERIA = {"id": 5, "name": "Frutería"}
TRIP = {
    "id": 8,
    "houseId": 1,
    "listIds": [3],
    "activeStoreId": 4,
    "allStores": False,
    "includeUnassigned": True,
    "stores": [
        {"storeId": 4, "position": 0, "billedTotal": None, "billedCurrency": None},
        {"storeId": 5, "position": 1, "billedTotal": None, "billedCurrency": None},
    ],
    "billedTotal": None,
    "billedCurrency": None,
}


def _conflict(session: dict) -> httpx2.HTTPStatusError:
    request = httpx2.Request("POST", "https://nc.example/ocs")
    response = httpx2.Response(
        409, json={"ocs": {"meta": {}, "data": session}}, request=request
    )
    return httpx2.HTTPStatusError("conflict", request=request, response=response)


@pytest.fixture
def shop(pantry):
    pantry.get_stores.return_value = [BONPREU, FRUITERIA]
    pantry.get_current_session.return_value = TRIP
    pantry.get_session_items.return_value = [_item(1, "milk"), _item(2, "eggs")]
    pantry.get_session_removed_items.return_value = [_item(6, "chocolate")]
    return pantry


async def test_view_without_a_trip_offers_the_house_stores(shop, tools):
    shop.get_current_session.return_value = None

    result = await tools.nc_pantry_shopping(ctx=CTX)

    assert result.active is False
    assert [s.name for s in result.stores] == ["Bonpreu", "Frutería"]
    shop.start_session.assert_not_awaited()


async def test_view_shows_the_active_store_and_what_is_left(shop, tools):
    result = await tools.nc_pantry_shopping(ctx=CTX)

    assert result.active_store is not None and result.active_store.name == "Bonpreu"
    assert [s.name for s in result.trip.stores] == ["Bonpreu", "Frutería"]
    assert [i.name for i in result.to_buy] == ["milk", "eggs"]
    assert [i.name for i in result.skipped] == ["chocolate"]


async def test_start_resumes_an_open_trip_instead_of_failing(shop, tools):
    result = await tools.nc_pantry_shopping(
        action="start", stores=["Frutería"], ctx=CTX
    )

    assert (result.resumed, result.trip.id) == (True, 8)
    shop.start_session.assert_not_awaited()


async def test_start_resolves_stores_in_order_over_every_list(shop, tools):
    shop.get_current_session.return_value = None
    shop.get_lists.return_value = [
        GROCERIES,
        {"id": 7, "houseId": 1, "name": "Farmacia"},
    ]
    shop.start_session.return_value = TRIP

    result = await tools.nc_pantry_shopping(
        action="start", stores=["fruteria", "bonpreu"], ctx=CTX
    )

    assert result.resumed is False
    shop.start_session.assert_awaited_once_with(
        1, [3, 7], [5, 4], include_unassigned=True, all_stores=False
    )


async def test_start_takes_over_a_trip_opened_meanwhile(shop, tools):
    shop.get_current_session.return_value = None
    shop.start_session.side_effect = _conflict(TRIP)

    result = await tools.nc_pantry_shopping(action="start", ctx=CTX)

    assert (result.resumed, result.trip.id) == (True, 8)


async def test_switch_store_only_goes_to_a_store_on_the_trip(shop, tools):
    shop.get_stores.return_value = [BONPREU, FRUITERIA, {"id": 9, "name": "Lidl"}]
    shop.advance_session.return_value = {**TRIP, "activeStoreId": 5}

    with pytest.raises(MCPError, match="No store matches 'lidl'"):
        await tools.nc_pantry_shopping(action="switch_store", store="lidl", ctx=CTX)
    result = await tools.nc_pantry_shopping(
        action="switch_store", store="FRUTERIA", ctx=CTX
    )

    shop.advance_session.assert_awaited_once_with(1, 8, 5)
    assert result.active_store is not None and result.active_store.id == 5


async def test_mark_checks_items_and_saves_prices_at_the_active_store(shop, tools):
    shop.get_session_items.side_effect = [
        [_item(1, "milk", prices=[_price(None, 1.0)]), _item(2, "eggs")],
        [_item(2, "eggs")],
    ]
    shop.update_item.return_value = _item(1, "milk")

    result = await tools.nc_pantry_shopping_mark(
        [
            ShoppingMarkInput(item="Milk", price=1.2),
            ShoppingMarkInput(item="bread"),
        ],
        ctx=CTX,
    )

    shop.set_session_item.assert_awaited_once_with(1, 8, 1, "check")
    shop.update_item.assert_awaited_once_with(
        1, 3, 1, {"prices": [_price(None, 1.0), _price(4, 1.2)]}
    )
    assert [i.id for i in result.items] == [1]
    assert (result.priced, result.price_store_id) == ([1], 4)
    assert len(result.not_found) == 1 and "bread" in result.not_found[0]
    assert result.remaining_count == 1


async def test_add_missing_adds_an_impulse_buy_and_checks_it(shop, tools):
    """Not on the trip: added to the trip's only list, then checked and priced."""
    shop.get_items.side_effect = [
        [],  # _add_items: what is already on the list
        [_item(9, "pan", prices=[_price(5, 2.0)])],  # re-read after adding
    ]
    shop.add_item.return_value = _item(9, "pan")
    shop.update_item.return_value = _item(9, "pan")

    result = await tools.nc_pantry_shopping_mark(
        [ShoppingMarkInput(item="pan", price=1.1), ShoppingMarkInput(item="milk")],
        add_missing=True,
        ctx=CTX,
    )

    assert shop.add_item.await_args.kwargs["name"] == "pan"
    assert [c.args[2] for c in shop.set_session_item.await_args_list] == [1, 9]
    # The price at another store survives.
    shop.update_item.assert_awaited_once_with(
        1, 3, 9, {"prices": [_price(5, 2.0), _price(4, 1.1)]}
    )
    assert (result.added_ids, result.not_found) == ([9], [])


async def test_add_missing_on_a_multi_list_trip_asks_which_list(shop, tools):
    shop.get_current_session.return_value = {**TRIP, "listIds": [3, 7]}

    result = await tools.nc_pantry_shopping_mark(
        [ShoppingMarkInput(item="pan")], add_missing=True, ctx=CTX
    )

    shop.add_item.assert_not_awaited()
    assert "Say which checklist" in result.not_found[0]


async def test_add_missing_only_goes_with_check(shop, tools):
    with pytest.raises(MCPError, match="add_missing only goes with action 'check'"):
        await tools.nc_pantry_shopping_mark(
            [ShoppingMarkInput(item="pan")], action="skip", add_missing=True, ctx=CTX
        )


async def test_mark_restore_looks_in_the_skipped_items(shop, tools):
    result = await tools.nc_pantry_shopping_mark(
        [ShoppingMarkInput(item="chocolate")], action="restore", ctx=CTX
    )

    shop.set_session_item.assert_awaited_once_with(1, 8, 6, "unskip")
    assert result.action == "restore"


async def test_mark_refuses_a_price_on_anything_but_check(shop, tools):
    with pytest.raises(MCPError, match="only goes with action 'check'"):
        await tools.nc_pantry_shopping_mark(
            [ShoppingMarkInput(item="milk", price=1)], action="skip", ctx=CTX
        )


async def test_mark_without_an_open_trip_says_how_to_start_one(shop, tools):
    shop.get_current_session.return_value = None

    with pytest.raises(MCPError, match="No shopping trip is open"):
        await tools.nc_pantry_shopping_mark([ShoppingMarkInput(item="milk")], ctx=CTX)


REVIEW = {
    "stores": [
        {
            "storeId": 4,
            "items": [_item(1, "milk", prices=[_price(4, 1.2)])],
            "estimate": [{"currency": "EUR", "min": 1.2, "max": 1.2}],
            "noPriceCount": 0,
            "billedTotal": None,
            "billedCurrency": None,
        }
    ],
    "grandTotal": [{"currency": "EUR", "min": 1.2, "max": 1.2}],
    "uncheckedCount": 1,
}


async def test_review_changes_nothing(shop, tools):
    shop.get_session_review.return_value = REVIEW

    result = await tools.nc_pantry_shopping_finish(ctx=CTX)

    assert result.status == "open"
    assert result.stores[0].store_name == "Bonpreu"
    assert result.grand_total[0].min == pytest.approx(1.2)
    shop.close_session.assert_not_awaited()
    shop.set_session_billed.assert_not_awaited()


async def test_close_records_what_was_paid_then_closes(shop, tools):
    one_store = {**TRIP, "stores": TRIP["stores"][:1]}
    shop.get_current_session.return_value = one_store
    shop.get_session_review.return_value = REVIEW
    shop.set_session_billed.return_value = one_store
    shop.close_session.return_value = {**one_store, "closedAt": 1}

    result = await tools.nc_pantry_shopping_finish(
        action="close", paid=[ShoppingPaidInput(amount=14.3)], ctx=CTX
    )

    shop.set_session_billed.assert_awaited_once_with(1, 8, 14.3, "EUR", 4)
    shop.close_session.assert_awaited_once_with(1, 8)
    assert result.status == "closed"


async def test_paid_without_a_store_on_a_two_store_trip_is_for_the_whole_trip(
    shop, tools
):
    shop.get_session_review.return_value = REVIEW
    shop.set_session_billed.return_value = {**TRIP, "billedTotal": 30.0}
    shop.close_session.return_value = {**TRIP, "billedTotal": 30.0}

    result = await tools.nc_pantry_shopping_finish(
        action="close", paid=[ShoppingPaidInput(amount=30)], ctx=CTX
    )

    shop.set_session_billed.assert_awaited_once_with(1, 8, 30, "EUR", None)
    assert result.paid == pytest.approx(30.0)


async def test_paid_goes_only_with_close(shop, tools):
    with pytest.raises(MCPError, match="only goes with action 'close'"):
        await tools.nc_pantry_shopping_finish(
            paid=[ShoppingPaidInput(amount=3)], ctx=CTX
        )


async def test_cancel_ends_the_trip_without_a_review(shop, tools):
    result = await tools.nc_pantry_shopping_finish(action="cancel", ctx=CTX)

    shop.abort_session.assert_awaited_once_with(1, 8)
    shop.get_session_review.assert_not_awaited()
    assert result.status == "cancelled"


async def test_cancel_of_a_trip_that_already_ended_says_so(shop, tools):
    shop.abort_session.side_effect = _conflict(TRIP)

    with pytest.raises(MCPError, match="had already ended"):
        await tools.nc_pantry_shopping_finish(action="cancel", ctx=CTX)
