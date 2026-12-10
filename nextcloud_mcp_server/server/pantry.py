"""MCP tools for the Nextcloud Pantry app.

Pantry nests everything under a house: lists, categories and items all live at
``/houses/{houseId}/...``. The tools take the house and the checklist by name or
ID, so a caller can say "add milk to Groceries" without listing IDs first. A
name that matches several entries is refused with the candidates, so the model
asks rather than guesses.
"""

import logging
import re
import unicodedata
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any, Literal

from httpx2 import HTTPStatusError, RequestError
from mcp.server.mcpserver import Context, MCPServer
from mcp.shared.exceptions import MCPError
from mcp.types import ToolAnnotations
from nextcloud_client import NextcloudClient

from nextcloud_mcp_server.auth import require_scopes
from nextcloud_mcp_server.capabilities import require_capability
from nextcloud_mcp_server.context import get_client
from nextcloud_mcp_server.models.pantry import (
    AddPantryItemsResponse,
    ListPantryCategoriesResponse,
    ListPantryHousesResponse,
    ListPantryItemsResponse,
    ListPantryListsResponse,
    PantryCategory,
    PantryEstimate,
    PantryHouse,
    PantryItem,
    PantryItemInput,
    PantryItemResponse,
    PantryItemsResponse,
    PantryList,
    PantryReviewStore,
    PantryShoppingFinishResponse,
    PantryShoppingItem,
    PantryShoppingMarkResponse,
    PantryShoppingResponse,
    PantryShoppingTrip,
    PantryStore,
    PantryTripStore,
    RemovePantryItemsResponse,
    ShoppingAction,
    ShoppingFinishAction,
    ShoppingMarkAction,
    ShoppingMarkInput,
    ShoppingPaidInput,
)
from nextcloud_mcp_server.observability.metrics import instrument_tool

logger = logging.getLogger(__name__)


@contextmanager
def _pantry_errors(action: str) -> Generator[None]:
    """Re-raise a Pantry failure as the message the model should act on."""
    try:
        yield
    except RequestError as e:
        raise MCPError(code=-1, message=f"Network error {action}: {e}")
    except HTTPStatusError as e:
        status = e.response.status_code
        if status == 404:
            detail = "not found, or you are not a member of that house"
        elif status == 403:
            detail = "you do not have permission for this in that house"
        else:
            detail = f"server error ({status})"
        raise MCPError(code=-1, message=f"Failed {action}: {detail}")


def pick(kind: str, query: str, options: list[dict[str, Any]]) -> dict[str, Any]:
    """The one entry of ``options`` that ``query`` names, by ID or by name.

    An exact name (ignoring case and accents) wins over a partial one, so "Casa" picks
    "Casa" even when "Casa playa" exists. Anything other than a single match
    raises with the candidates, so the model can ask the user.
    """
    matches = _matches(query, options)
    if len(matches) == 1:
        return matches[0]
    raise MCPError(code=-1, message=_no_single_match(kind, query, matches, options))


def _fold(text: str) -> str:
    """``text`` for comparison: case and accents ignored ("Frutería" = "fruteria").

    Names often arrive dictated, and speech-to-text drops or adds accents.
    """
    decomposed = unicodedata.normalize("NFKD", text.strip().casefold())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def _matches(query: str, options: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The entries of ``options`` that ``query`` names: by ID, exact, then partial."""
    wanted = _fold(query)
    if wanted.isdigit():
        by_id = [o for o in options if o["id"] == int(wanted)]
        if by_id:
            return by_id[:1]
    # Accents count only when they are what tells two names apart ("A", "À").
    exact = [o for o in options if o["name"].casefold() == query.strip().casefold()]
    folded = [o for o in options if _fold(o["name"]) == wanted]
    return exact or folded or [o for o in options if wanted in _fold(o["name"])]


def _no_single_match(
    kind: str, query: str, matches: list[dict[str, Any]], options: list[dict]
) -> str:
    listed = ", ".join(f"'{o['name']}' (id {o['id']})" for o in matches or options)
    if not matches:
        return f"No {kind} matches '{query}'. Have: {listed or 'none'}"
    return f"'{query}' matches several {kind}s: {listed}"


async def _house_id(client: NextcloudClient, house: str | None) -> int:
    with _pantry_errors("listing Pantry houses"):
        houses = await client.pantry.get_houses()
    if house is not None:
        return pick("house", house, houses)["id"]
    if len(houses) == 1:
        return houses[0]["id"]
    if not houses:
        raise MCPError(code=-1, message="You are not a member of any Pantry house")
    listed = ", ".join(f"'{h['name']}' (id {h['id']})" for h in houses)
    raise MCPError(code=-1, message=f"Say which house: {listed}")


async def _house_and_list(
    client: NextcloudClient, house: str | None, checklist: str
) -> tuple[int, int]:
    house_id = await _house_id(client, house)
    with _pantry_errors(f"listing checklists of house {house_id}"):
        lists = await client.pantry.get_lists(house_id)
    return house_id, pick("checklist", checklist, lists)["id"]


async def _category_id(
    client: NextcloudClient, house_id: int, category: str, cache: list[dict]
) -> int:
    """Resolve a category name or ID, fetching the categories at most once."""
    if not cache:
        with _pantry_errors(f"listing categories of house {house_id}"):
            cache.extend(await client.pantry.get_categories(house_id))
    return pick("category", category, cache)["id"]


# A leading amount: "2", "1.5", "1,5", "1/2", "1 1/2", "1½" or "½".
_FRACTIONS = {"½": 1 / 2, "⅓": 1 / 3, "⅔": 2 / 3, "¼": 1 / 4, "¾": 3 / 4, "⅛": 1 / 8}
_AMOUNT = re.compile(
    r"\s*(\d+\s+\d+/\d+|\d+/\d+|\d+(?:[.,]\d+)?[½⅓⅔¼¾⅛]?|[½⅓⅔¼¾⅛])\s*(.*)",
    re.DOTALL,
)
# shortcut: a fixed list of English and Spanish units; an unknown unit stays
# in the name ("2 sprigs thyme"), which still reads fine on a shopping list.
_UNITS = frozenset(
    "g gr kg mg ml cl dl l lt oz lb lbs tsp tbsp cup cups pinch clove cloves can cans"
    " cucharada cucharadas cucharadita cucharaditas taza tazas pizca pizcas"
    " diente dientes lata latas sobre sobres".split()
)
_FILLER = re.compile(r"^(?:de|of)\s+", re.IGNORECASE)


def _amount(text: str) -> float:
    total = 0.0
    for part in text.replace(",", ".").split():
        if part[-1] in _FRACTIONS:
            total += _FRACTIONS[part[-1]] + (float(part[:-1]) if part[:-1] else 0)
        elif "/" in part:
            num, den = part.split("/")
            total += int(num) / int(den) if int(den) else 0
        else:
            total += float(part)
    return total


def ingredient_to_item(text: str, factor: float, description: str) -> PantryItemInput:
    """Split a Cookbook ingredient line into a Pantry item, scaling its amount.

    "200 g de harina" at ``factor=2`` becomes name "harina", quantity "400 g".
    A line with no leading amount is kept whole as the name.
    """
    match = _AMOUNT.match(text)
    if match is None or not match.group(2).strip():
        return PantryItemInput(name=text.strip()[:255], description=description)
    amount, rest = match.groups()
    if factor != 1:
        amount = f"{round(_amount(amount) * factor, 2):g}"
    unit, _, name = rest.partition(" ")
    if unit.rstrip(".").casefold() in _UNITS and name.strip():
        amount = f"{amount} {unit}"
        rest = name
    name = _FILLER.sub("", rest.strip()) or rest.strip()
    return PantryItemInput(
        name=name[:255], quantity=amount[:64], description=description
    )


def _servings(recipe_yield: object) -> int:
    """Cookbook's ``recipeYield`` as a positive int (it may be "4 servings")."""
    found = re.search(r"\d+", str(recipe_yield))
    return max(int(found.group()), 1) if found else 1


async def _add_items(
    client: NextcloudClient, house_id: int, list_id: int, items: list[PantryItemInput]
) -> AddPantryItemsResponse:
    """Add ``items`` to a checklist, skipping or reopening ones already there."""
    with _pantry_errors(f"listing items of checklist {list_id}"):
        current = await client.pantry.get_items(house_id, list_id)
    pending = {i["name"].strip().casefold(): i for i in current if not i["done"]}
    done = {i["name"].strip().casefold(): i for i in current if i["done"]}

    categories: list[dict] = []
    added: list[PantryItem] = []
    reopened: list[PantryItem] = []
    skipped: list[PantryItem] = []
    for item in items:
        key = item.name.strip().casefold()
        if key in pending:
            skipped.append(PantryItem(**pending[key]))
            continue
        category_id = (
            await _category_id(client, house_id, item.category, categories)
            if item.category is not None
            else None
        )
        progress = f"({len(added) + len(reopened)} of {len(items)} already done)"
        with _pantry_errors(f"adding '{item.name}' to checklist {list_id} {progress}"):
            if key in done:
                item_id = done[key]["id"]
                fields = {
                    "quantity": item.quantity,
                    "categoryId": category_id,
                    "description": item.description,
                }
                fields = {k: v for k, v in fields.items() if v is not None}
                if fields:
                    await client.pantry.update_item(house_id, list_id, item_id, fields)
                data = await client.pantry.set_item_done(
                    house_id, list_id, item_id, False
                )
                reopened.append(PantryItem(**data))
            else:
                data = await client.pantry.add_item(
                    house_id,
                    list_id,
                    name=item.name,
                    quantity=item.quantity,
                    category_id=category_id,
                    description=item.description,
                )
                added.append(PantryItem(**data))
        # The same name twice in one call is added once.
        pending[key] = data

    return AddPantryItemsResponse(
        house_id=house_id,
        list_id=list_id,
        added=added,
        reopened=reopened,
        skipped=skipped,
    )


# --- Shopping mode ---

DEFAULT_CURRENCY = "EUR"
_PRICE_KEYS = ("storeId", "priceType", "priceMin", "priceMax", "priceCurrency")
#: The mark actions, mapped to Pantry's item routes.
_ITEM_ROUTES: dict[ShoppingMarkAction, str] = {
    "check": "check",
    "uncheck": "uncheck",
    "skip": "skip",
    "restore": "unskip",
}


def with_price(
    prices: list[dict[str, Any]], store_id: int | None, amount: float, currency: str
) -> list[dict[str, Any]]:
    """``prices`` with the one for ``store_id`` set to ``amount``, the rest kept.

    Pantry's ``prices`` replaces an item's whole price list, so a price for one
    store is written by sending every other price back unchanged.
    """
    kept = [
        {k: p.get(k) for k in _PRICE_KEYS}
        for p in prices
        if p.get("storeId") != store_id
    ]
    return [
        *kept,
        {
            "storeId": store_id,
            "priceType": "set",
            "priceMin": amount,
            "priceMax": None,
            "priceCurrency": currency.upper(),
        },
    ]


def _conflict_body(e: HTTPStatusError) -> dict[str, Any] | None:
    """The session a 409 from a shopping route carries, if it parses."""
    try:
        return e.response.json()["ocs"]["data"]
    except (ValueError, KeyError, TypeError):
        logger.warning("Pantry 409 without a session in its body", exc_info=True)
        return None


async def _open_trip(client: NextcloudClient) -> dict[str, Any]:
    with _pantry_errors("looking up the open shopping trip"):
        session = await client.pantry.get_current_session()
    if not session:
        raise MCPError(
            code=-1,
            message="No shopping trip is open. Start one with nc_pantry_shopping "
            "(action 'start')",
        )
    return session


async def _stores(client: NextcloudClient, house_id: int) -> list[dict[str, Any]]:
    with _pantry_errors(f"listing stores of house {house_id}"):
        return await client.pantry.get_stores(house_id)


def _trip_stores(session: dict[str, Any], stores: list[dict]) -> list[dict]:
    """The house stores that are on the trip, in the trip's visiting order."""
    by_id = {s["id"]: s for s in stores}
    ordered = sorted(session.get("stores") or [], key=lambda s: s.get("position", 0))
    return [by_id[s["storeId"]] for s in ordered if s["storeId"] in by_id]


def _trip(session: dict[str, Any], stores: list[dict]) -> PantryShoppingTrip:
    names = {s["id"]: s["name"] for s in stores}
    ordered = sorted(session.get("stores") or [], key=lambda s: s.get("position", 0))
    return PantryShoppingTrip(
        **{k: v for k, v in session.items() if k != "stores"},
        stores=[PantryTripStore(**s, name=names.get(s["storeId"])) for s in ordered],
    )


async def _trip_view(
    client: NextcloudClient,
    session: dict[str, Any],
    stores: list[dict],
    resumed: bool = False,
) -> PantryShoppingResponse:
    house_id, session_id = session["houseId"], session["id"]
    with _pantry_errors(f"listing the items of shopping trip {session_id}"):
        to_buy = await client.pantry.get_session_items(house_id, session_id)
        skipped = await client.pantry.get_session_removed_items(house_id, session_id)
    active = next((s for s in stores if s["id"] == session.get("activeStoreId")), None)
    return PantryShoppingResponse(
        active=True,
        resumed=resumed,
        house_id=house_id,
        trip=_trip(session, stores),
        active_store=PantryStore(**active) if active else None,
        to_buy=[PantryShoppingItem(**i) for i in to_buy],
        skipped=[PantryShoppingItem(**i) for i in skipped],
    )


async def _mark_candidates(
    client: NextcloudClient, house_id: int, session_id: int, action: ShoppingMarkAction
) -> list[dict[str, Any]]:
    """The items ``action`` can apply to: what it can find them by name in."""
    with _pantry_errors(f"listing the items of shopping trip {session_id}"):
        if action == "uncheck":
            review = await client.pantry.get_session_review(house_id, session_id)
            return [i for store in review["stores"] for i in store["items"]]
        if action == "restore":
            return await client.pantry.get_session_removed_items(house_id, session_id)
        return await client.pantry.get_session_items(house_id, session_id)


async def _trip_list(
    client: NextcloudClient, session: dict[str, Any], checklist: str | None
) -> int | None:
    """The trip checklist to add missing items to, or ``None`` when ambiguous."""
    list_ids = session.get("listIds") or []
    if checklist is None:
        return list_ids[0] if len(list_ids) == 1 else None
    house_id = session["houseId"]
    with _pantry_errors(f"listing checklists of house {house_id}"):
        lists = await client.pantry.get_lists(house_id)
    return pick("checklist", checklist, [x for x in lists if x["id"] in list_ids])["id"]


def _review(review: dict[str, Any], stores: list[dict]) -> dict[str, Any]:
    """Pantry's trip review as ``PantryShoppingFinishResponse`` fields."""
    names = {s["id"]: s["name"] for s in stores}
    return {
        "stores": [
            PantryReviewStore(
                store_id=r["storeId"],
                store_name=names.get(r["storeId"]),
                items=[PantryShoppingItem(**i) for i in r["items"]],
                estimate=[PantryEstimate(**e) for e in r["estimate"]],
                no_price_count=r["noPriceCount"],
                paid=r.get("billedTotal"),
                paid_currency=r.get("billedCurrency"),
            )
            for r in review["stores"]
        ],
        "grand_total": [PantryEstimate(**e) for e in review["grandTotal"]],
        "unchecked_count": review["uncheckedCount"],
    }


async def _item_prices(
    client: NextcloudClient,
    house_id: int,
    list_id: int,
    item_id: int,
    price: float,
    currency: str | None,
    store: str | None,
) -> list[dict[str, Any]]:
    """The item's price list with ``price`` set for ``store`` (or any store)."""
    if price < 0:
        raise MCPError(code=-1, message="price cannot be negative")
    store_id = (
        pick("store", store, await _stores(client, house_id))["id"] if store else None
    )
    with _pantry_errors(f"listing items of checklist {list_id}"):
        items = await client.pantry.get_items(house_id, list_id)
    item = next((i for i in items if i["id"] == item_id), None)
    if item is None:
        raise MCPError(code=-1, message=f"Item {item_id} is not on checklist {list_id}")
    return with_price(
        item.get("prices") or [], store_id, price, currency or DEFAULT_CURRENCY
    )


def configure_pantry_tools(mcp: MCPServer):
    """Configure Pantry app MCP tools."""

    @mcp.tool(
        title="List Pantry Houses",
        annotations=ToolAnnotations(read_only_hint=True, open_world_hint=True),
    )
    @require_scopes("pantry.read")
    @instrument_tool
    async def nc_pantry_list_houses(ctx: Context) -> ListPantryHousesResponse:
        """List the Pantry houses (households) the user is a member of."""
        client = await get_client(ctx)
        with _pantry_errors("listing Pantry houses"):
            houses = [PantryHouse(**h) for h in await client.pantry.get_houses()]
        return ListPantryHousesResponse(houses=houses, total_count=len(houses))

    @mcp.tool(
        title="List Pantry Checklists",
        annotations=ToolAnnotations(read_only_hint=True, open_world_hint=True),
    )
    @require_scopes("pantry.read")
    @instrument_tool
    async def nc_pantry_list_lists(
        ctx: Context, house: str | None = None
    ) -> ListPantryListsResponse:
        """List the active checklists of a Pantry house.

        Args:
            house: House name or ID. Omit it when the user belongs to a single
                house.
        """
        client = await get_client(ctx)
        house_id = await _house_id(client, house)
        with _pantry_errors(f"listing checklists of house {house_id}"):
            lists = [PantryList(**x) for x in await client.pantry.get_lists(house_id)]
        return ListPantryListsResponse(
            house_id=house_id, lists=lists, total_count=len(lists)
        )

    @mcp.tool(
        title="List Pantry Categories",
        annotations=ToolAnnotations(read_only_hint=True, open_world_hint=True),
    )
    @require_scopes("pantry.read")
    @instrument_tool
    async def nc_pantry_list_categories(
        ctx: Context, house: str | None = None
    ) -> ListPantryCategoriesResponse:
        """List the item categories of a Pantry house.

        Args:
            house: House name or ID. Omit it when the user belongs to a single
                house.
        """
        client = await get_client(ctx)
        house_id = await _house_id(client, house)
        with _pantry_errors(f"listing categories of house {house_id}"):
            categories = [
                PantryCategory(**c)
                for c in await client.pantry.get_categories(house_id)
            ]
        return ListPantryCategoriesResponse(
            house_id=house_id, categories=categories, total_count=len(categories)
        )

    @mcp.tool(
        title="Get Pantry Checklist Items",
        annotations=ToolAnnotations(read_only_hint=True, open_world_hint=True),
    )
    @require_scopes("pantry.read")
    @instrument_tool
    async def nc_pantry_get_items(
        checklist: str,
        ctx: Context,
        house: str | None = None,
        include_done: bool = False,
    ) -> ListPantryItemsResponse:
        """Get the items on a Pantry checklist.

        Args:
            checklist: Checklist name or ID, e.g. 'Groceries'.
            house: House name or ID. Omit it when the user belongs to a single
                house.
            include_done: Also return the items already checked off.
        """
        client = await get_client(ctx)
        house_id, list_id = await _house_and_list(client, house, checklist)
        with _pantry_errors(f"listing items of checklist {list_id}"):
            raw = await client.pantry.get_items(house_id, list_id)
        items = [PantryItem(**i) for i in raw if include_done or not i["done"]]
        return ListPantryItemsResponse(
            house_id=house_id, list_id=list_id, items=items, total_count=len(items)
        )

    @mcp.tool(
        title="Add Pantry Items",
        annotations=ToolAnnotations(idempotent_hint=False, open_world_hint=True),
    )
    @require_scopes("pantry.write")
    @instrument_tool
    async def nc_pantry_add_items(
        checklist: str,
        items: list[PantryItemInput],
        ctx: Context,
        house: str | None = None,
    ) -> AddPantryItemsResponse:
        """Add one or more items to a Pantry checklist without duplicating them.

        Takes a list so a whole shopping run lands in one call, e.g.
        ``[{"name": "milk", "quantity": "2 l"}, {"name": "eggs"}]``.

        Names are compared case-insensitively with what is already on the list:

        - already pending: left as it is and returned under ``skipped``.
        - on the list but checked off: unchecked (and given the new quantity,
          category or description, if any) and returned under ``reopened``.
        - otherwise: created and returned under ``added``.

        Pantry has no bulk endpoint, so items are sent one at a time. A failure
        partway leaves the earlier ones in place and the error says how many.

        Args:
            checklist: Checklist name or ID, e.g. 'Groceries'.
            items: Items to add. Only ``name`` is required.
            house: House name or ID. Omit it when the user belongs to a single
                house.
        """
        if not items:
            raise MCPError(code=-1, message="No items given to add")

        client = await get_client(ctx)
        house_id, list_id = await _house_and_list(client, house, checklist)
        return await _add_items(client, house_id, list_id, items)

    @mcp.tool(
        title="Update Pantry Item",
        # No etag or version on an item: the same fields twice leave the same
        # end state (ADR-017, HTTP PUT without version control).
        annotations=ToolAnnotations(idempotent_hint=True, open_world_hint=True),
    )
    @require_scopes("pantry.write")
    @instrument_tool
    async def nc_pantry_update_item(
        checklist: str,
        item_id: int,
        ctx: Context,
        house: str | None = None,
        name: str | None = None,
        quantity: str | None = None,
        category: str | None = None,
        description: str | None = None,
        price: float | None = None,
        currency: str | None = None,
        store: str | None = None,
    ) -> PantryItemResponse:
        """Change an item's name, quantity, category, description or price.

        Only the arguments given are changed. Pass an empty string to clear the
        quantity, the category or the description. Use
        ``nc_pantry_check_items`` to check an item off.

        A price is per unit and belongs to one store, or to any store when
        ``store`` is omitted. Setting it keeps the item's prices at other
        stores. During a shopping trip, ``nc_pantry_shopping_mark`` can save
        the price as items are checked.

        Args:
            checklist: Checklist name or ID the item is on.
            item_id: Item ID, from nc_pantry_get_items.
            house: House name or ID. Omit it when the user belongs to a single
                house.
            category: Category name or ID. An empty string removes the category.
            price: Unit price.
            currency: Currency code of ``price``. Defaults to EUR.
            store: Store name or ID the price is for. Omit for any store.
        """
        if price is None and (currency is not None or store is not None):
            raise MCPError(code=-1, message="currency and store only go with price")
        client = await get_client(ctx)
        house_id, list_id = await _house_and_list(client, house, checklist)
        fields: dict[str, Any] = {
            k: v
            for k, v in {
                "name": name,
                "quantity": quantity,
                "description": description,
            }.items()
            if v is not None
        }
        if category is not None:
            # Pantry clears the category on 0.
            fields["categoryId"] = (
                await _category_id(client, house_id, category, []) if category else 0
            )
        if price is not None:
            fields["prices"] = await _item_prices(
                client, house_id, list_id, item_id, price, currency, store
            )
        if not fields:
            raise MCPError(code=-1, message="No fields given to update")

        with _pantry_errors(f"updating item {item_id} on checklist {list_id}"):
            data = await client.pantry.update_item(house_id, list_id, item_id, fields)
        return PantryItemResponse(item=PantryItem(**data))

    @mcp.tool(
        title="Check Pantry Items",
        annotations=ToolAnnotations(idempotent_hint=True, open_world_hint=True),
    )
    @require_scopes("pantry.write")
    @instrument_tool
    async def nc_pantry_check_items(
        checklist: str,
        item_ids: list[int],
        ctx: Context,
        done: bool = True,
        house: str | None = None,
    ) -> PantryItemsResponse:
        """Check items off a Pantry checklist, or put them back (``done=false``).

        Items already in the requested state are returned unchanged. IDs that
        are not on the checklist come back in ``skipped_ids``.

        Args:
            checklist: Checklist name or ID the items are on.
            item_ids: Item IDs, from nc_pantry_get_items.
            done: True to check off, false to uncheck.
            house: House name or ID. Omit it when the user belongs to a single
                house.
        """
        if not item_ids:
            raise MCPError(code=-1, message="No items given")

        client = await get_client(ctx)
        house_id, list_id = await _house_and_list(client, house, checklist)
        with _pantry_errors(f"listing items of checklist {list_id}"):
            current = {
                i["id"]: i for i in await client.pantry.get_items(house_id, list_id)
            }

        result: list[PantryItem] = []
        for item_id in item_ids:
            item = current.get(item_id)
            if item is None:
                continue
            if item["done"] != done:
                # Only items in the other state are toggled, which is also what
                # keeps Pantry < 0.39 (no target state, always flips) correct.
                with _pantry_errors(f"checking item {item_id} on checklist {list_id}"):
                    item = await client.pantry.set_item_done(
                        house_id, list_id, item_id, done
                    )
            result.append(PantryItem(**item))
        return PantryItemsResponse(
            house_id=house_id,
            items=result,
            skipped_ids=[i for i in item_ids if i not in current],
        )

    @mcp.tool(
        title="Remove Pantry Items",
        annotations=ToolAnnotations(
            destructive_hint=True, idempotent_hint=True, open_world_hint=True
        ),
    )
    @require_scopes("pantry.write")
    @require_capability("pantry", feature="batch-operations")
    @instrument_tool
    async def nc_pantry_remove_items(
        item_ids: list[int], ctx: Context, house: str | None = None
    ) -> RemovePantryItemsResponse:
        """Remove items from Pantry by moving them to the house trash.

        They can be restored from the trash in Pantry until the house's
        retention period empties it.

        Args:
            item_ids: Item IDs, from nc_pantry_get_items.
            house: House name or ID. Omit it when the user belongs to a single
                house.
        """
        if not item_ids:
            raise MCPError(code=-1, message="No items given")

        client = await get_client(ctx)
        house_id = await _house_id(client, house)
        with _pantry_errors(f"removing items from house {house_id}"):
            data = await client.pantry.delete_items(house_id, item_ids)
        # Batch delete answers `items: []` (it only fills it for move/copy), so
        # what was removed is what was asked for minus what Pantry skipped.
        skipped = data["skipped"]
        return RemovePantryItemsResponse(
            house_id=house_id,
            removed_ids=[i for i in item_ids if i not in skipped],
            skipped_ids=skipped,
        )

    @mcp.tool(
        title="Add Recipe Ingredients to Pantry",
        annotations=ToolAnnotations(idempotent_hint=False, open_world_hint=True),
    )
    @require_scopes("cookbook.read", "pantry.write")
    @instrument_tool
    async def nc_pantry_add_recipe_ingredients(
        recipe_id: int,
        checklist: str,
        ctx: Context,
        servings: int | None = None,
        house: str | None = None,
    ) -> AddPantryItemsResponse:
        """Add a Cookbook recipe's ingredients to a Pantry checklist.

        Each ingredient line is split into a name and a quantity ("200 g de
        harina" becomes "harina", "200 g"), scaled to ``servings``, and noted
        with the recipe's name. Items go through the same rules as
        ``nc_pantry_add_items``, so an ingredient already pending on the list is
        skipped rather than duplicated.

        Args:
            recipe_id: Cookbook recipe ID.
            checklist: Checklist name or ID, e.g. 'Groceries'.
            servings: Servings to shop for. Omit to use the recipe's own yield.
            house: House name or ID. Omit it when the user belongs to a single
                house.
        """
        client = await get_client(ctx)
        try:
            recipe = await client.cookbook.get_recipe(recipe_id)
        except HTTPStatusError as e:
            if e.response.status_code == 404:
                raise MCPError(code=-1, message=f"Recipe {recipe_id} not found")
            raise MCPError(
                code=-1,
                message=f"Failed reading recipe {recipe_id}: "
                f"server error ({e.response.status_code})",
            )
        except RequestError as e:
            raise MCPError(code=-1, message=f"Network error reading recipe: {e}")

        lines = [t for t in recipe.get("recipeIngredient") or [] if t.strip()]
        if not lines:
            raise MCPError(code=-1, message=f"Recipe {recipe_id} has no ingredients")
        factor = servings / _servings(recipe.get("recipeYield")) if servings else 1
        note = f"From: {recipe.get('name', f'recipe {recipe_id}')}"
        items = [ingredient_to_item(t, factor, note) for t in lines]

        house_id, list_id = await _house_and_list(client, house, checklist)
        return await _add_items(client, house_id, list_id, items)

    @mcp.tool(
        title="Pantry Shopping Trip",
        # 'view' only reads, but 'start' and 'switch_store' write, and
        # annotations are per tool.
        annotations=ToolAnnotations(idempotent_hint=False, open_world_hint=True),
    )
    @require_scopes("pantry.write")
    @require_capability("pantry", feature="shopping")
    @instrument_tool
    async def nc_pantry_shopping(
        ctx: Context,
        action: ShoppingAction = "view",
        house: str | None = None,
        checklists: list[str] | None = None,
        stores: list[str] | None = None,
        include_unassigned: bool = True,
        all_stores: bool = False,
        store: str | None = None,
    ) -> PantryShoppingResponse:
        """View, start or move along a shopping trip (Pantry's shopping mode).

        A user has at most one open trip, across every house. It survives a
        dropped conversation. Items checked on a trip are only checked off
        their lists when the trip is closed (``nc_pantry_shopping_finish``).

        Actions:

        - ``view`` (default): the open trip, with the active store, what is
          still to buy there and what was skipped. With no trip open, returns
          ``active=false`` and the house's stores to choose from.
        - ``start``: start a trip over ``checklists`` (default: every list of
          the house), visiting ``stores`` in order. If a trip is already open,
          it is returned with ``resumed=true`` instead.
        - ``switch_store``: make ``store``, one of the trip's stores, the
          active one, and return what to buy there.

        Args:
            action: What to do.
            house: House name or ID, for ``start`` and for ``view`` with no
                trip open. Omit it when the user belongs to a single house.
            checklists: For ``start``: checklist names or IDs to shop.
            stores: For ``start``: store names or IDs, in visiting order. Omit
                to shop without stores.
            include_unassigned: For ``start``: also list items that have no
                store when narrowing to a store.
            all_stores: For ``start``: shop every store in ``stores`` from one
                combined list instead of one store at a time.
            store: For ``switch_store``: the store to go to.
        """
        client = await get_client(ctx)

        if action == "switch_store":
            if not store:
                raise MCPError(code=-1, message="Say which store to switch to")
            session = await _open_trip(client)
            house_stores = await _stores(client, session["houseId"])
            target = pick("store", store, _trip_stores(session, house_stores))
            with _pantry_errors(f"switching shopping trip {session['id']} store"):
                session = await client.pantry.advance_session(
                    session["houseId"], session["id"], target["id"]
                )
            return await _trip_view(client, session, house_stores)

        with _pantry_errors("looking up the open shopping trip"):
            session = await client.pantry.get_current_session()
        if session:
            house_stores = await _stores(client, session["houseId"])
            return await _trip_view(
                client, session, house_stores, resumed=action == "start"
            )

        house_id = await _house_id(client, house)
        house_stores = await _stores(client, house_id)
        if action == "view":
            return PantryShoppingResponse(
                active=False,
                house_id=house_id,
                stores=[PantryStore(**s) for s in house_stores],
            )

        with _pantry_errors(f"listing checklists of house {house_id}"):
            lists = await client.pantry.get_lists(house_id)
        if checklists:
            list_ids = [pick("checklist", c, lists)["id"] for c in checklists]
        else:
            list_ids = [x["id"] for x in lists]
        if not list_ids:
            raise MCPError(code=-1, message=f"House {house_id} has no checklists")
        store_ids = [pick("store", s, house_stores)["id"] for s in stores or []]

        with _pantry_errors("starting a shopping trip"):
            try:
                session = await client.pantry.start_session(
                    house_id,
                    list_ids,
                    store_ids,
                    include_unassigned=include_unassigned,
                    all_stores=all_stores,
                )
                resumed = False
            except HTTPStatusError as e:
                # Another client opened a trip since the lookup above: Pantry
                # answers 409 with that trip, which is resumed instead.
                if e.response.status_code != 409:
                    raise
                open_session = _conflict_body(e)
                if open_session is None:
                    raise
                session, resumed = open_session, True
        if session["houseId"] != house_id:
            house_stores = await _stores(client, session["houseId"])
        return await _trip_view(client, session, house_stores, resumed=resumed)

    @mcp.tool(
        title="Mark Pantry Shopping Items",
        annotations=ToolAnnotations(idempotent_hint=False, open_world_hint=True),
    )
    @require_scopes("pantry.write")
    @require_capability("pantry", feature="shopping")
    @instrument_tool
    async def nc_pantry_shopping_mark(
        items: list[ShoppingMarkInput],
        ctx: Context,
        action: ShoppingMarkAction = "check",
        currency: str = DEFAULT_CURRENCY,
        add_missing: bool = False,
        checklist: str | None = None,
    ) -> PantryShoppingMarkResponse:
        """Check, uncheck, skip or restore items on the open shopping trip.

        Several items in one call, by name or ID, e.g.
        ``[{"item": "milk", "price": 1.2}, {"item": "eggs"}]``. Checking an
        item records it on the trip, and it is checked off its list when the trip
        is closed. Items that cannot be matched come back in ``not_found``
        with the reason, and the others are still acted on.

        Actions:

        - ``check`` (default): bought, at the active store. An optional
          ``price`` per item is saved as its unit price at the active store
          (at any store when the trip has no active store).
        - ``uncheck``: undo a check.
        - ``skip``: leave it out of this trip only. It stays on its list.
        - ``restore``: bring a skipped item back.

        With ``add_missing``, an item bought on impulse that is not on the trip
        is added to ``checklist`` (as ``nc_pantry_add_items`` would, so one
        already on the list is reused) and checked in the same call. Those come
        back in ``added_ids``.

        Args:
            items: Items to act on. Only ``item`` is required.
            action: What to do to every item given.
            currency: Currency code of the prices. Defaults to EUR.
            add_missing: For ``check``: add items not on the trip to a
                checklist, then check them.
            checklist: For ``add_missing``: checklist name or ID to add them
                to. Omit it when the trip covers a single checklist.
        """
        if not items:
            raise MCPError(code=-1, message="No items given")
        if action != "check" and any(i.price is not None for i in items):
            raise MCPError(code=-1, message="A price only goes with action 'check'")
        if action != "check" and add_missing:
            raise MCPError(code=-1, message="add_missing only goes with action 'check'")

        client = await get_client(ctx)
        session = await _open_trip(client)
        house_id, session_id = session["houseId"], session["id"]
        candidates = await _mark_candidates(client, house_id, session_id, action)
        price_store = session.get("activeStoreId")

        resolved: list[tuple[ShoppingMarkInput, dict[str, Any]]] = []
        missing: list[ShoppingMarkInput] = []
        not_found: list[str] = []
        for wanted in items:
            matches = _matches(wanted.item, candidates)
            if len(matches) == 1:
                resolved.append((wanted, matches[0]))
            elif not matches and add_missing:
                missing.append(wanted)
            else:
                not_found.append(
                    _no_single_match("item", wanted.item, matches, candidates)
                )

        added_ids: list[int] = []
        if missing:
            list_id = await _trip_list(client, session, checklist)
            if list_id is None:
                not_found.extend(
                    f"'{w.item}' is not on the trip. Say which checklist to add it to"
                    for w in missing
                )
            else:
                added = await _add_items(
                    client,
                    house_id,
                    list_id,
                    [PantryItemInput(name=w.item.strip()) for w in missing],
                )
                # _add_items reuses an item already on the list (pending or
                # done), so each name maps to exactly one item.
                by_name = {
                    i.name.strip().casefold(): i.id
                    for i in [*added.added, *added.reopened, *added.skipped]
                }
                # Re-read them whole: the models drop ``prices``, which a price
                # write must send back for the other stores.
                with _pantry_errors(f"listing items of checklist {list_id}"):
                    raw = {
                        i["id"]: i
                        for i in await client.pantry.get_items(house_id, list_id)
                    }
                for wanted in missing:
                    item_id = by_name[wanted.item.strip().casefold()]
                    added_ids.append(item_id)
                    resolved.append((wanted, raw[item_id]))

        acted: dict[int, dict[str, Any]] = {}
        priced: list[int] = []
        for wanted, item in resolved:
            progress = f"({len(acted)} of {len(items)} already done)"
            with _pantry_errors(f"marking '{item['name']}' {progress}"):
                if item["id"] not in acted:
                    await client.pantry.set_session_item(
                        house_id, session_id, item["id"], _ITEM_ROUTES[action]
                    )
                if wanted.price is not None:
                    prices = with_price(
                        item.get("prices") or [], price_store, wanted.price, currency
                    )
                    item = await client.pantry.update_item(
                        house_id, item["listId"], item["id"], {"prices": prices}
                    )
                    priced.append(item["id"])
            acted[item["id"]] = item

        with _pantry_errors(f"listing the items of shopping trip {session_id}"):
            remaining = await client.pantry.get_session_items(house_id, session_id)
        return PantryShoppingMarkResponse(
            house_id=house_id,
            trip_id=session_id,
            action=action,
            items=[PantryShoppingItem(**i) for i in acted.values()],
            priced=priced,
            price_store_id=price_store if priced else None,
            added_ids=list(dict.fromkeys(added_ids)),
            not_found=not_found,
            remaining_count=len(remaining),
        )

    @mcp.tool(
        title="Finish Pantry Shopping Trip",
        # 'review' only reads; 'cancel' ends the trip without checking anything
        # off, and annotations are per tool.
        annotations=ToolAnnotations(
            destructive_hint=True, idempotent_hint=False, open_world_hint=True
        ),
    )
    @require_scopes("pantry.write")
    @require_capability("pantry", feature="shopping")
    @instrument_tool
    async def nc_pantry_shopping_finish(
        ctx: Context,
        action: ShoppingFinishAction = "review",
        paid: list[ShoppingPaidInput] | None = None,
        currency: str = DEFAULT_CURRENCY,
    ) -> PantryShoppingFinishResponse:
        """Review, close or cancel the open shopping trip.

        Actions:

        - ``review`` (default): what was checked at each store, the estimated
          total by currency, how many items had no price and how many are
          still unchecked. Changes nothing.
        - ``close``: record what was actually paid (``paid``, optional), then
          finish the trip: everything checked on it is checked off its list.
          Returns the final review.
        - ``cancel``: end the trip without checking anything off. Use it only
          when the user asks to cancel or discard the trip.

        Args:
            action: What to do.
            paid: For ``close``: amounts paid, e.g. ``[{"amount": 42.5}]`` for
                the whole trip, or one per store
                ``[{"amount": 30, "store": "Bonpreu"}, ...]``.
            currency: Currency code of ``paid``. Defaults to EUR.
        """
        if paid and action != "close":
            raise MCPError(code=-1, message="paid only goes with action 'close'")

        client = await get_client(ctx)
        session = await _open_trip(client)
        house_id, session_id = session["houseId"], session["id"]

        if action == "cancel":
            with _pantry_errors(f"cancelling shopping trip {session_id}"):
                try:
                    await client.pantry.abort_session(house_id, session_id)
                except HTTPStatusError as e:
                    if e.response.status_code != 409:
                        raise
                    raise MCPError(
                        code=-1, message=f"Shopping trip {session_id} had already ended"
                    )
            return PantryShoppingFinishResponse(
                house_id=house_id, trip_id=session_id, status="cancelled"
            )

        house_stores = await _stores(client, house_id)
        trip_stores = _trip_stores(session, house_stores)
        # Resolve every store before writing any amount, so a wrong store name
        # leaves nothing half-recorded.
        billed = [
            (
                amount.amount,
                pick("store", amount.store, trip_stores)["id"]
                if amount.store
                else trip_stores[0]["id"]
                if len(trip_stores) == 1
                else None,
            )
            for amount in paid or []
        ]
        for total, store_id in billed:
            with _pantry_errors(f"recording the amount paid on trip {session_id}"):
                session = await client.pantry.set_session_billed(
                    house_id, session_id, total, currency.upper(), store_id
                )

        with _pantry_errors(f"reviewing shopping trip {session_id}"):
            review = _review(
                await client.pantry.get_session_review(house_id, session_id),
                house_stores,
            )
        status: Literal["open", "closed"] = "open"
        if action == "close":
            with _pantry_errors(f"closing shopping trip {session_id}"):
                session = await client.pantry.close_session(house_id, session_id)
            status = "closed"
        return PantryShoppingFinishResponse(
            house_id=house_id,
            trip_id=session_id,
            status=status,
            paid=session.get("billedTotal"),
            paid_currency=session.get("billedCurrency"),
            **review,
        )
