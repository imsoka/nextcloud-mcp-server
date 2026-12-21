"""MCP tools for the Nextcloud Pantry app.

Pantry nests everything under a house: checklists, inventories (what is in
stock at home), categories and items all live at
``/houses/{houseId}/...``. The tools take the house and the checklist by name or
ID, so a caller can say "add milk to Groceries" without listing IDs first. A
name that matches several entries is refused with the candidates, so the model
asks rather than guesses.
"""

import logging
import re
import unicodedata
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from datetime import UTC, date, datetime, time
from typing import Any, Literal

from httpx2 import HTTPStatusError, RequestError
from mcp.server.mcpserver import Context, MCPServer
from mcp.shared.exceptions import MCPError
from mcp.types import ToolAnnotations
from nextcloud_client import NextcloudClient
from nextcloud_client.pantry import ListKind

from nextcloud_mcp_server.auth import require_scopes
from nextcloud_mcp_server.capabilities import require_capability
from nextcloud_mcp_server.context import get_client
from nextcloud_mcp_server.models.pantry import (
    AddPantryItemsResponse,
    AddPantryStockResponse,
    AdjustPantryStockResponse,
    ListPantryCategoriesResponse,
    ListPantryHousesResponse,
    ListPantryInventoriesResponse,
    ListPantryItemsResponse,
    ListPantryListsResponse,
    ListPantryStoresAndLabelsResponse,
    MovePantryItemsResponse,
    PantryCategory,
    PantryChecklistItemInput,
    PantryDefaultsInput,
    PantryEstimate,
    PantryHouse,
    PantryInventory,
    PantryItem,
    PantryItemImageResponse,
    PantryItemInput,
    PantryItemResponse,
    PantryItemsResponse,
    PantryLabel,
    PantryList,
    PantryListAction,
    PantryListDetails,
    PantryListKind,
    PantryListResponse,
    PantryReviewStore,
    PantryShoppingFinishResponse,
    PantryShoppingItem,
    PantryShoppingMarkResponse,
    PantryShoppingResponse,
    PantryShoppingTrip,
    PantryStockChange,
    PantryStockInput,
    PantryStockItem,
    PantryStockItemResponse,
    PantryStockResponse,
    PantryStore,
    PantryTripStore,
    RemovePantryItemsResponse,
    ShoppingAction,
    ShoppingFinishAction,
    ShoppingMarkAction,
    ShoppingMarkInput,
    ShoppingPaidInput,
    StockLevel,
    StockMode,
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
        elif status == 400:
            detail = _pantry_message(e) or "Pantry refused the request (400)"
        else:
            detail = f"server error ({status})"
        raise MCPError(code=-1, message=f"Failed {action}: {detail}")


def _pantry_message(e: HTTPStatusError) -> str | None:
    """Why Pantry refused a request, in its own words."""
    try:
        return e.response.json()["ocs"]["meta"]["message"] or None
    except (ValueError, KeyError, TypeError):
        logger.warning("Pantry error without a message in its body", exc_info=True)
        return None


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


async def _inventories(client: NextcloudClient, house_id: int) -> list[dict[str, Any]]:
    with _pantry_errors(f"listing inventories of house {house_id}"):
        return await client.pantry.get_lists(house_id, kind="inventory")


async def _house_and_inventory(
    client: NextcloudClient, house: str | None, inventory: str
) -> tuple[int, int]:
    house_id = await _house_id(client, house)
    options = await _inventories(client, house_id)
    return house_id, pick("inventory", inventory, options)["id"]


async def _any_list(
    client: NextcloudClient, house_id: int, query: str, archived: bool = False
) -> tuple[int, ListKind]:
    """The checklist or inventory ``query`` names. They share one ID space."""
    options: list[dict[str, Any]] = []
    kinds: tuple[ListKind, ...] = ("checklist", "inventory")
    with _pantry_errors(f"listing the lists of house {house_id}"):
        for kind in kinds:
            lists = await client.pantry.get_lists(
                house_id, kind=kind, archived=archived
            )
            options.extend({**x, "kind": kind} for x in lists)
    found = pick("archived list" if archived else "list", query, options)
    return found["id"], found["kind"]


class _Names:
    """Resolves what an item on one list refers to by name.

    Categories, labels and stores are each fetched at most once. A category or
    label can be limited to one list, and Pantry does not refuse another list's
    on an item: it just never shows it, so only the usable ones are offered.
    """

    def __init__(self, client: NextcloudClient, house_id: int, list_id: int):
        self._client = client
        self._house_id = house_id
        self._list_id = list_id
        self._cache: dict[str, list[dict[str, Any]]] = {}

    def _usable(self, options: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [o for o in options if o.get("listId") in (None, self._list_id)]

    async def category(self, name: str) -> int:
        if "category" not in self._cache:
            with _pantry_errors(f"listing categories of house {self._house_id}"):
                self._cache["category"] = self._usable(
                    await self._client.pantry.get_categories(self._house_id)
                )
        return pick("category", name, self._cache["category"])["id"]

    async def labels(self, names: list[str]) -> list[int]:
        if names and "label" not in self._cache:
            with _pantry_errors(f"listing labels of house {self._house_id}"):
                self._cache["label"] = self._usable(
                    await self._client.pantry.get_labels(self._house_id)
                )
        return [pick("label", n, self._cache["label"])["id"] for n in names]

    async def stores(self, names: list[str]) -> list[int]:
        if names and "store" not in self._cache:
            self._cache["store"] = await _stores(self._client, self._house_id)
        return [pick("store", n, self._cache["store"])["id"] for n in names]


async def _refs(
    names: _Names,
    category: str | None,
    stores: list[str] | None,
    labels: list[str] | None,
) -> dict[str, Any]:
    """The Pantry fields for a category, stores and labels given by name.

    ``None`` leaves a field out. An empty value clears it, for which Pantry
    takes category 0.
    """
    fields: dict[str, Any] = {}
    if category is not None:
        fields["categoryId"] = await names.category(category) if category else 0
    if stores is not None:
        fields["storeIds"] = await names.stores(stores)
    if labels is not None:
        fields["labelIds"] = await names.labels(labels)
    return fields


def _given(**fields: Any) -> dict[str, Any]:
    """``fields`` without the ones that were not given."""
    return {k: v for k, v in fields.items() if v is not None}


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
    client: NextcloudClient,
    house_id: int,
    list_id: int,
    items: Sequence[PantryItemInput],
) -> AddPantryItemsResponse:
    """Add ``items`` to a checklist, skipping or reopening ones already there."""
    with _pantry_errors(f"listing items of checklist {list_id}"):
        current = await client.pantry.get_items(house_id, list_id)
    pending = {i["name"].strip().casefold(): i for i in current if not i["done"]}
    done = {i["name"].strip().casefold(): i for i in current if i["done"]}

    names = _Names(client, house_id, list_id)
    added: list[PantryItem] = []
    reopened: list[PantryItem] = []
    skipped: list[PantryItem] = []
    for item in items:
        key = item.name.strip().casefold()
        if key in pending:
            skipped.append(PantryItem(**pending[key]))
            continue
        fields = {
            **_given(
                quantity=item.quantity,
                description=item.description,
                barcode=item.barcode,
            ),
            **await _refs(names, item.category or None, item.stores, item.labels),
        }
        if isinstance(item, PantryChecklistItemInput):
            fields |= _given(
                rrule=item.rrule,
                repeatFromCompletion=item.repeat_from_completion,
                deleteOnDone=item.delete_on_done,
            )
        progress = f"({len(added) + len(reopened)} of {len(items)} already done)"
        with _pantry_errors(f"adding '{item.name}' to checklist {list_id} {progress}"):
            if key in done:
                item_id = done[key]["id"]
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
                    quantity=fields.pop("quantity", None),
                    category_id=fields.pop("categoryId", None),
                    description=fields.pop("description", None),
                    fields=fields,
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
    kind: ListKind = "checklist",
) -> list[dict[str, Any]]:
    """The item's price list with ``price`` set for ``store`` (or any store)."""
    if price < 0:
        raise MCPError(code=-1, message="price cannot be negative")
    store_id = (
        pick("store", store, await _stores(client, house_id))["id"] if store else None
    )
    with _pantry_errors(f"listing items of {kind} {list_id}"):
        items = await client.pantry.get_items(house_id, list_id, kind=kind)
    item = next((i for i in items if i["id"] == item_id), None)
    if item is None:
        raise MCPError(code=-1, message=f"Item {item_id} is not on {kind} {list_id}")
    return with_price(
        item.get("prices") or [], store_id, price, currency or DEFAULT_CURRENCY
    )


# --- Inventories (stock) ---

_FIRST_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def stock_text(text: str) -> str:
    """``text`` with a decimal comma in its first number as a dot.

    Pantry counts with the first number of a stock amount and reads only dots,
    so it would take "1,5 L" for 1.
    """
    return re.sub(r"^(\D*\d+),(?=\d)", r"\1.", text, count=1)


def change_amount(on_hand: str | None, target: str | None, change: float) -> str | None:
    """``on_hand`` plus ``change``, never below 0, keeping the words around it.

    "4 eggs" and -1 give "3 eggs". An empty amount counts as 0, worded like the
    target. ``None`` when the amount has no number to change ("some").
    """
    text = stock_text((on_hand or "").strip())
    if not text:
        text = _FIRST_NUMBER.sub("0", stock_text((target or "").strip()), count=1)
        if _FIRST_NUMBER.search(text) is None:
            text = "0"
    found = _FIRST_NUMBER.search(text)
    if found is None:
        return None
    amount = max(float(found.group()) + change, 0)
    # Six places, as Pantry rounds: 1.2 - 1.1 is 0.1, without float noise.
    number = f"{amount:.6f}".rstrip("0").rstrip(".")
    return text[: found.start()] + number + text[found.end() :]


def _midnight(day: date) -> int:
    """``day`` as Pantry stores dates. It rounds, so any timezone's will do."""
    return int(datetime.combine(day, time(), UTC).timestamp())


def _stock_fields(
    quantity: str | None,
    target: str | None,
    reorder_point: str | None,
    stock_mode: StockMode | None,
    stock_level: StockLevel | None,
    expires_on: date | Literal[""] | None,
    shelf_life_days: int | None,
) -> dict[str, Any]:
    fields = _given(
        quantity=quantity,
        target=target,
        reorderPoint=reorder_point,
        stockMode=stock_mode,
        stockLevel=stock_level,
        shelfLifeDays=shelf_life_days,
    )
    for key in ("quantity", "target", "reorderPoint"):
        if key in fields:
            fields[key] = stock_text(fields[key])
    if expires_on is not None:
        fields["expiresAt"] = _midnight(expires_on) if expires_on else 0
    return fields


async def _stock(
    client: NextcloudClient, house_id: int, list_id: int | None
) -> list[dict[str, Any]]:
    """The items of one inventory, or of every inventory of the house."""
    if list_id is None:
        with _pantry_errors(f"listing the stock of house {house_id}"):
            return await client.pantry.get_all_stock(house_id)
    with _pantry_errors(f"listing items of inventory {list_id}"):
        return await client.pantry.get_items(house_id, list_id, kind="inventory")


async def _link_target(
    client: NextcloudClient, house_id: int, list_id: int, query: str
) -> int:
    """The checklist item ``query`` names, among those an inventory can link to."""
    with _pantry_errors("looking up checklist items to link to"):
        rows = await client.pantry.get_link_targets(house_id, list_id, query)
        if not rows:
            # Pantry's search minds accents and _matches does not.
            rows = await client.pantry.get_link_targets(house_id, list_id)
    options = [{**row, "id": row["itemId"]} for row in rows]
    matches = _matches(query, options)
    if len(matches) == 1:
        return matches[0]["id"]
    # The same product is often on several checklists, so say which is where.
    shown = [{**m, "name": f"{m['name']} in {m['listName']}"} for m in matches]
    raise MCPError(
        code=-1,
        message=_no_single_match("linkable checklist item", query, shown, options),
    )


# --- List settings ---


async def _item_defaults(
    names: _Names, defaults: PantryDefaultsInput, kind: ListKind
) -> dict[str, dict[str, Any]]:
    """``defaults`` as Pantry's ``{key: {"mode", "value"}}`` patch."""
    refs = await _refs(names, defaults.category, defaults.stores, defaults.labels)
    recurrence = None
    if defaults.rrule is not None or defaults.delete_on_done is not None:
        if defaults.rrule and defaults.delete_on_done:
            raise MCPError(
                code=-1, message="rrule and delete_on_done exclude each other"
            )
        once = "once" if defaults.delete_on_done else "none"
        recurrence = {
            "kind": "recurring" if defaults.rrule else once,
            "rrule": defaults.rrule or None,
            "repeatFromCompletion": False,
        }
    fixed = _given(
        category=refs.get("categoryId"),
        stores=refs.get("storeIds"),
        labels=refs.get("labelIds"),
        quantity=defaults.quantity,
        recurrence=recurrence,
        stock_mode=defaults.stock_mode,
        target=defaults.target,
        reorder_point=defaults.reorder_point,
        shelf_life_days=defaults.shelf_life_days,
    )
    patch: dict[str, dict[str, Any]] = {
        **{k: {"mode": "fixed", "value": v} for k, v in fixed.items()},
        **{k: {"mode": "remember"} for k in defaults.remember},
        **{k: {"mode": "none"} for k in defaults.clear},
    }
    foreign = (
        {"stock_mode", "target", "reorder_point", "shelf_life_days"}
        if kind == "checklist"
        else {"recurrence"}
    )
    if wrong := sorted(foreign & patch.keys()):
        raise MCPError(
            code=-1, message=f"Defaults not available on a {kind}: {', '.join(wrong)}"
        )
    keys = {
        "stock_mode": "stockMode",
        "reorder_point": "reorderPoint",
        "shelf_life_days": "shelfLifeDays",
    }
    return {keys.get(k, k): v for k, v in patch.items()}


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
        """List the active checklists (shopping lists) of a Pantry house.

        What is in stock at home is in ``nc_pantry_list_inventories``.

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
        items: list[PantryChecklistItemInput],
        ctx: Context,
        house: str | None = None,
    ) -> AddPantryItemsResponse:
        """Add one or more items to a Pantry checklist without duplicating them.

        Takes a list so a whole shopping run lands in one call, e.g.
        ``[{"name": "milk", "quantity": "2 l"}, {"name": "eggs"}]``.

        Names are compared case-insensitively with what is already on the list:

        - already pending: left as it is and returned under ``skipped``.
        - on the list but checked off: unchecked (and given the new fields, if
          any) and returned under ``reopened``.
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
        stores: list[str] | None = None,
        labels: list[str] | None = None,
        barcode: str | None = None,
        rrule: str | None = None,
        repeat_from_completion: bool | None = None,
        delete_on_done: bool | None = None,
        sort_order: int | None = None,
        quantity_from_stock: bool = False,
    ) -> PantryItemResponse:
        """Change any field of a checklist item.

        Only the arguments given are changed. Pass an empty string (or an empty
        list, for stores and labels) to clear a field. Use
        ``nc_pantry_check_items`` to check an item off,
        ``nc_pantry_move_items`` to move it to another list and
        ``nc_pantry_set_item_image`` for its image.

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
            stores: Names or IDs of the stores it is bought at. Replaces them.
            labels: Label names or IDs. Replaces them.
            barcode: Barcode (EAN/UPC).
            rrule: RFC 5545 RRULE it reopens by, e.g. 'FREQ=WEEKLY'.
            repeat_from_completion: Count ``rrule`` from when it is checked off
                rather than from when it was created.
            delete_on_done: Delete it when it is checked off (a one-off).
            sort_order: Position in the list's custom order, lowest first.
            quantity_from_stock: For an item linked to stock whose quantity was
                set by hand: let stock set the quantity again.
        """
        if price is None and (currency is not None or store is not None):
            raise MCPError(code=-1, message="currency and store only go with price")
        client = await get_client(ctx)
        house_id, list_id = await _house_and_list(client, house, checklist)
        fields: dict[str, Any] = {
            **_given(
                name=name,
                quantity=quantity,
                description=description,
                barcode=barcode,
                rrule=rrule,
                repeatFromCompletion=repeat_from_completion,
                deleteOnDone=delete_on_done,
                sortOrder=sort_order,
                quantityPinned=False if quantity_from_stock else None,
            ),
            **await _refs(_Names(client, house_id, list_id), category, stores, labels),
        }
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

        Checking off an item linked to stock (its ``restocks``) adds the
        quantity bought to that inventory, and unchecking takes it back out, so
        do not also adjust the stock.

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
        """Remove checklist or inventory items by moving them to the house trash.

        They can be restored from the trash in Pantry until the house's
        retention period empties it.

        Args:
            item_ids: Item IDs, from nc_pantry_get_items or nc_pantry_get_stock.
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
          finish the trip: everything checked on it is checked off its list,
          and items linked to stock restock their inventory.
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

    # --- Inventories (stock). Pantry's `features` lists nothing for them, so
    # these gate on the version whose API they were written against.

    @mcp.tool(
        title="List Pantry Inventories",
        annotations=ToolAnnotations(read_only_hint=True, open_world_hint=True),
    )
    @require_scopes("pantry.read")
    @require_capability("pantry", min_version="0.39.0")
    @instrument_tool
    async def nc_pantry_list_inventories(
        ctx: Context, house: str | None = None
    ) -> ListPantryInventoriesResponse:
        """List the inventories of a Pantry house: where stock is kept at home.

        For example the fridge, the freezer or the cupboard, each with how many
        of its items need restocking.

        Args:
            house: House name or ID. Omit it when the user belongs to a single
                house.
        """
        client = await get_client(ctx)
        house_id = await _house_id(client, house)
        inventories = [
            PantryInventory(**x) for x in await _inventories(client, house_id)
        ]
        return ListPantryInventoriesResponse(
            house_id=house_id, inventories=inventories, total_count=len(inventories)
        )

    @mcp.tool(
        title="Get Pantry Stock",
        annotations=ToolAnnotations(read_only_hint=True, open_world_hint=True),
    )
    @require_scopes("pantry.read")
    @require_capability("pantry", min_version="0.39.0")
    @instrument_tool
    async def nc_pantry_get_stock(
        ctx: Context,
        inventory: str | None = None,
        house: str | None = None,
        needs_restock: bool = False,
    ) -> PantryStockResponse:
        """Get what is in stock at home, in one inventory or in all of them.

        A counted item has a ``quantity`` on hand and a ``target``. A level item
        is just full, low or out, and its ``quantity`` is what to buy.

        Args:
            inventory: Inventory name or ID, e.g. 'Fridge'. Omit for all.
            house: House name or ID. Omit it when the user belongs to a single
                house.
            needs_restock: Only items that are low, out, expiring or expired.
        """
        client = await get_client(ctx)
        if inventory is None:
            house_id, list_id = await _house_id(client, house), None
        else:
            house_id, list_id = await _house_and_inventory(client, house, inventory)
        items = [PantryStockItem(**i) for i in await _stock(client, house_id, list_id)]
        if needs_restock:
            items = [
                i
                for i in items
                if i.stockStatus in ("low", "out")
                or i.expiryStatus in ("expiring", "expired")
            ]
        return PantryStockResponse(
            house_id=house_id, items=items, total_count=len(items)
        )

    @mcp.tool(
        title="Add Pantry Stock Items",
        annotations=ToolAnnotations(idempotent_hint=False, open_world_hint=True),
    )
    @require_scopes("pantry.write")
    @require_capability("pantry", min_version="0.39.0")
    @instrument_tool
    async def nc_pantry_add_stock_items(
        inventory: str,
        items: list[PantryStockInput],
        ctx: Context,
        house: str | None = None,
    ) -> AddPantryStockResponse:
        """Start tracking one or more items in a Pantry inventory.

        E.g. ``[{"name": "eggs", "quantity": "4 eggs", "target": "12 eggs"},
        {"name": "flour", "stock_mode": "level", "quantity": "1 kg"}]``.

        An item whose name is already in the inventory is left untouched and
        returned under ``skipped``: use ``nc_pantry_adjust_stock`` to add to it.
        Without a number in both quantity and target, Pantry cannot tell when a
        counted item runs low.

        Items are sent one at a time. A failure partway leaves the earlier ones
        in place and the error says how many.

        Args:
            inventory: Inventory name or ID, e.g. 'Fridge'.
            items: Items to add. Only ``name`` is required.
            house: House name or ID. Omit it when the user belongs to a single
                house.
        """
        if not items:
            raise MCPError(code=-1, message="No items given to add")

        client = await get_client(ctx)
        house_id, list_id = await _house_and_inventory(client, house, inventory)
        present = {
            i["name"].strip().casefold(): i
            for i in await _stock(client, house_id, list_id)
        }
        names = _Names(client, house_id, list_id)
        added: list[PantryStockItem] = []
        skipped: list[PantryStockItem] = []
        for item in items:
            key = item.name.strip().casefold()
            if key in present:
                skipped.append(PantryStockItem(**present[key]))
                continue
            fields = {
                **_given(description=item.description, barcode=item.barcode),
                **await _refs(names, item.category or None, item.stores, item.labels),
                **_stock_fields(
                    item.quantity,
                    item.target,
                    item.reorder_point,
                    item.stock_mode,
                    item.stock_level,
                    item.expires_on,
                    item.shelf_life_days,
                ),
            }
            with _pantry_errors(
                f"adding '{item.name}' to inventory {list_id} "
                f"({len(added)} of {len(items)} already done)"
            ):
                data = await client.pantry.add_item(
                    house_id, list_id, name=item.name, fields=fields, kind="inventory"
                )
            added.append(PantryStockItem(**data))
            present[key] = data
        return AddPantryStockResponse(
            house_id=house_id, list_id=list_id, added=added, skipped=skipped
        )

    @mcp.tool(
        title="Adjust Pantry Stock",
        annotations=ToolAnnotations(idempotent_hint=False, open_world_hint=True),
    )
    @require_scopes("pantry.write")
    @require_capability("pantry", min_version="0.39.0")
    @instrument_tool
    async def nc_pantry_adjust_stock(
        changes: list[PantryStockChange], ctx: Context, house: str | None = None
    ) -> AdjustPantryStockResponse:
        """Use up or add stock of counted items, several in one call.

        E.g. ``[{"item": "eggs", "change": -2}, {"item": "milk", "change": 1}]``.
        The change is in the item's own unit and stock never goes below 0. When
        an item runs low, Pantry adds it to the shopping list it is linked to.

        A change that cannot be made (no such item, the item is in several
        inventories, or it is tracked by level) comes back in ``not_changed``
        with the reason, and the others are still made. Use
        ``nc_pantry_update_stock_item`` to set an exact amount or a level.

        Args:
            changes: What to change, by item name or ID.
            house: House name or ID. Omit it when the user belongs to a single
                house.
        """
        if not changes:
            raise MCPError(code=-1, message="No changes given")

        client = await get_client(ctx)
        house_id = await _house_id(client, house)
        inventories = await _inventories(client, house_id)
        places = {x["id"]: x["name"] for x in inventories}
        # Resolve every inventory before writing, so a wrong name changes nothing.
        wanted_in = [
            pick("inventory", c.inventory, inventories)["id"] if c.inventory else None
            for c in changes
        ]
        stock = {i["id"]: i for i in await _stock(client, house_id, None)}

        changed: dict[int, dict[str, Any]] = {}
        not_changed: list[str] = []
        for change, list_id in zip(changes, wanted_in, strict=True):
            options = [
                i for i in stock.values() if list_id is None or i["listId"] == list_id
            ]
            matches = _matches(change.item, options)
            if len(matches) != 1:
                shown = [
                    {**i, "name": f"{i['name']} in {places.get(i['listId'], '?')}"}
                    for i in matches
                ]
                not_changed.append(
                    _no_single_match("stock item", change.item, shown, options)
                )
                continue
            item = matches[0]
            if item["stockMode"] == "level":
                not_changed.append(
                    f"'{item['name']}' (id {item['id']}) is tracked by level "
                    "(full, low or out), not by amount"
                )
                continue
            quantity = change_amount(
                item.get("quantity"), item.get("target"), change.change
            )
            if quantity is None:
                not_changed.append(
                    f"'{item['name']}' (id {item['id']}) has no number in its "
                    f"quantity: '{item['quantity']}'"
                )
                continue
            with _pantry_errors(
                f"changing the stock of '{item['name']}' "
                f"({len(changed)} items already changed)"
            ):
                data = await client.pantry.update_item(
                    house_id,
                    item["listId"],
                    item["id"],
                    {"quantity": quantity},
                    kind="inventory",
                )
            # Kept, so a second change to the same item adds to this one.
            stock[item["id"]] = changed[item["id"]] = data
        return AdjustPantryStockResponse(
            house_id=house_id,
            items=[PantryStockItem(**i) for i in changed.values()],
            not_changed=not_changed,
        )

    @mcp.tool(
        title="Update Pantry Stock Item",
        # As nc_pantry_update_item: no etag, so the same fields twice leave the
        # same end state.
        annotations=ToolAnnotations(idempotent_hint=True, open_world_hint=True),
    )
    @require_scopes("pantry.write")
    @require_capability("pantry", min_version="0.39.0")
    @instrument_tool
    async def nc_pantry_update_stock_item(
        inventory: str,
        item_id: int,
        ctx: Context,
        house: str | None = None,
        name: str | None = None,
        quantity: str | None = None,
        stock_mode: StockMode | None = None,
        stock_level: StockLevel | None = None,
        target: str | None = None,
        reorder_point: str | None = None,
        expires_on: date | Literal[""] | None = None,
        shelf_life_days: int | None = None,
        category: str | None = None,
        description: str | None = None,
        stores: list[str] | None = None,
        labels: list[str] | None = None,
        barcode: str | None = None,
        price: float | None = None,
        currency: str | None = None,
        store: str | None = None,
        sort_order: int | None = None,
    ) -> PantryStockItemResponse:
        """Change any field of an inventory item: amount, level, target, expiry...

        Only the arguments given are changed. Pass an empty string (an empty
        list for stores and labels, 0 for the shelf life) to clear a field. The
        name, description, category, barcode, stores and labels are shared with
        the checklist item it is linked to, so changing them changes both.

        To use some up or add some, prefer ``nc_pantry_adjust_stock``. To move
        it to another inventory use ``nc_pantry_move_items``, and for its image
        ``nc_pantry_set_item_image``.

        Args:
            inventory: Inventory name or ID the item is in.
            item_id: Item ID, from nc_pantry_get_stock.
            house: House name or ID. Omit it when the user belongs to a single
                house.
            quantity: Counted item: exact amount on hand, e.g. '4 eggs'. Level
                item: amount to buy when it runs low.
            stock_mode: 'count', or 'level' for full/low/out. Switching
                converts the item's values.
            stock_level: Level item: 'full', 'low' or 'out'.
            target: Counted item: how much to have when full.
            reorder_point: Counted item: low at or below this.
            expires_on: Last day it is good (YYYY-MM-DD).
            shelf_life_days: Days it keeps. Every restock renews the date.
            category: Category name or ID.
            stores: Names or IDs of the stores it is bought at. Replaces them.
            labels: Label names or IDs. Replaces them.
            barcode: Barcode (EAN/UPC).
            price: Unit price, at ``store`` or at any store when omitted.
            currency: Currency code of ``price``. Defaults to EUR.
            store: Store name or ID the price is for.
            sort_order: Position in the custom order, lowest first.
        """
        if price is None and (currency is not None or store is not None):
            raise MCPError(code=-1, message="currency and store only go with price")
        client = await get_client(ctx)
        house_id, list_id = await _house_and_inventory(client, house, inventory)
        fields = {
            **_given(
                name=name,
                description=description,
                barcode=barcode,
                sortOrder=sort_order,
            ),
            **await _refs(_Names(client, house_id, list_id), category, stores, labels),
            **_stock_fields(
                quantity,
                target,
                reorder_point,
                stock_mode,
                stock_level,
                expires_on,
                shelf_life_days,
            ),
        }
        if price is not None:
            fields["prices"] = await _item_prices(
                client,
                house_id,
                list_id,
                item_id,
                price,
                currency,
                store,
                kind="inventory",
            )
        if not fields:
            raise MCPError(code=-1, message="No fields given to update")

        with _pantry_errors(f"updating item {item_id} in inventory {list_id}"):
            data = await client.pantry.update_item(
                house_id, list_id, item_id, fields, kind="inventory"
            )
        return PantryStockItemResponse(item=PantryStockItem(**data))

    @mcp.tool(
        title="Link Pantry Stock Item",
        annotations=ToolAnnotations(idempotent_hint=True, open_world_hint=True),
    )
    @require_scopes("pantry.write")
    @require_capability("pantry", min_version="0.39.0")
    @instrument_tool
    async def nc_pantry_link_stock_item(
        inventory: str,
        item_id: int,
        checklist_item: str | None,
        ctx: Context,
        house: str | None = None,
    ) -> PantryStockItemResponse:
        """Link an inventory item to the checklist item that restocks it.

        Once linked, running low puts the checklist item on the shopping list
        with the missing amount, and checking it off there restocks the
        inventory. Both sides also share name, description, category, barcode,
        stores and labels from then on. A new link replaces the previous one.

        An inventory with a restock checklist (``nc_pantry_manage_list``) links
        its items by name on its own.

        Args:
            inventory: Inventory name or ID the item is in.
            item_id: Inventory item ID, from nc_pantry_get_stock.
            checklist_item: Checklist item name or ID, from any checklist of
                the house. Null unlinks, and stops low stock from being added
                to a shopping list.
            house: House name or ID. Omit it when the user belongs to a single
                house.
        """
        client = await get_client(ctx)
        house_id, list_id = await _house_and_inventory(client, house, inventory)
        target_id = None
        if checklist_item is not None:
            if checklist_item.strip().isdigit():
                target_id = int(checklist_item)
            else:
                target_id = await _link_target(
                    client, house_id, list_id, checklist_item
                )
        with _pantry_errors(f"linking item {item_id} of inventory {list_id}"):
            data = await client.pantry.link_stock_item(
                house_id, list_id, item_id, target_id
            )
        return PantryStockItemResponse(item=PantryStockItem(**data))

    # --- Any list ---

    @mcp.tool(
        title="List Pantry Stores and Labels",
        annotations=ToolAnnotations(read_only_hint=True, open_world_hint=True),
    )
    @require_scopes("pantry.read")
    @instrument_tool
    async def nc_pantry_list_stores_and_labels(
        ctx: Context, house: str | None = None
    ) -> ListPantryStoresAndLabelsResponse:
        """List the stores and item labels of a Pantry house.

        Args:
            house: House name or ID. Omit it when the user belongs to a single
                house.
        """
        client = await get_client(ctx)
        house_id = await _house_id(client, house)
        stores = await _stores(client, house_id)
        with _pantry_errors(f"listing labels of house {house_id}"):
            labels = await client.pantry.get_labels(house_id)
        return ListPantryStoresAndLabelsResponse(
            house_id=house_id,
            stores=[PantryStore(**s) for s in stores],
            labels=[PantryLabel(**x) for x in labels],
        )

    @mcp.tool(
        title="Move or Copy Pantry Items",
        annotations=ToolAnnotations(idempotent_hint=False, open_world_hint=True),
    )
    @require_scopes("pantry.write")
    @require_capability("pantry", min_version="0.39.0")
    @instrument_tool
    async def nc_pantry_move_items(
        item_ids: list[int],
        to: str,
        ctx: Context,
        house: str | None = None,
        copy: bool = False,
    ) -> MovePantryItemsResponse:
        """Move or copy items to another checklist or inventory.

        Between a checklist and an inventory, items keep only the fields the
        destination has. To have the same product on both, link them with
        ``nc_pantry_link_stock_item`` instead.

        Args:
            item_ids: Item IDs, from nc_pantry_get_items or nc_pantry_get_stock.
            to: Name or ID of the destination checklist or inventory.
            house: House name or ID. Omit it when the user belongs to a single
                house.
            copy: Copy them, leaving the originals where they are.
        """
        if not item_ids:
            raise MCPError(code=-1, message="No items given")

        client = await get_client(ctx)
        house_id = await _house_id(client, house)
        list_id, _ = await _any_list(client, house_id, to)
        with _pantry_errors(f"moving items to list {list_id}"):
            data = await client.pantry.move_items(
                house_id, item_ids, list_id, copy=copy
            )
        skipped = data["skipped"]
        return MovePantryItemsResponse(
            house_id=house_id,
            list_id=list_id,
            moved_ids=[i for i in item_ids if i not in skipped],
            skipped_ids=skipped,
        )

    @mcp.tool(
        title="Set Pantry Item Image",
        annotations=ToolAnnotations(idempotent_hint=False, open_world_hint=True),
    )
    @require_scopes("files.read", "pantry.write")
    @require_capability("pantry", min_version="0.39.0")
    @instrument_tool
    async def nc_pantry_set_item_image(
        pantry_list: str,
        item_id: int,
        image_path: str | None,
        ctx: Context,
        house: str | None = None,
    ) -> PantryItemImageResponse:
        """Set a checklist or inventory item's image from a Nextcloud file.

        The image is copied into Pantry, so the whole house sees it and the
        original can be moved or deleted.

        Args:
            pantry_list: Name or ID of the checklist or inventory it is on.
            item_id: Item ID.
            image_path: Path of the image in the user's files, e.g.
                'Photos/milk.jpg'. Null removes the item's image.
            house: House name or ID. Omit it when the user belongs to a single
                house.
        """
        client = await get_client(ctx)
        house_id = await _house_id(client, house)
        list_id, kind = await _any_list(client, house_id, pantry_list)
        file_id = None
        if image_path is not None:
            with _pantry_errors(f"looking up '{image_path}'"):
                found = await client.webdav.get_fileid(image_path)
            if found is None:
                raise MCPError(code=-1, message=f"No file at '{image_path}'")
            file_id = int(found)
        with _pantry_errors(f"setting the image of item {item_id}"):
            data = await client.pantry.set_item_image(
                house_id, list_id, item_id, file_id, kind=kind
            )
        return PantryItemImageResponse(
            item_id=item_id, image_file_id=data.get("imageFileId")
        )

    @mcp.tool(
        title="Manage Pantry List",
        annotations=ToolAnnotations(idempotent_hint=False, open_world_hint=True),
    )
    @require_scopes("pantry.write")
    @require_capability("pantry", min_version="0.39.0")
    @instrument_tool
    async def nc_pantry_manage_list(
        action: PantryListAction,
        ctx: Context,
        pantry_list: str | None = None,
        house: str | None = None,
        kind: PantryListKind = "checklist",
        name: str | None = None,
        description: str | None = None,
        icon: str | None = None,
        color: str | None = None,
        sort_order: int | None = None,
        restock_checklist: str | None = None,
        expiry_warning_days: int | None = None,
        stock_summary: bool | None = None,
        item_defaults: PantryDefaultsInput | None = None,
    ) -> PantryListResponse:
        """Create, change, duplicate or archive a checklist or an inventory.

        Actions:

        - ``create``: a new list of ``kind`` called ``name``, with any of the
          settings below.
        - ``update``: change the settings given of ``pantry_list``.
        - ``duplicate``: copy ``pantry_list`` and its items into a new list
          called ``name``.
        - ``archive`` / ``unarchive``: put it away, or bring it back.

        Args:
            action: What to do.
            pantry_list: Name or ID of the checklist or inventory, for every
                action but ``create``.
            house: House name or ID. Omit it when the user belongs to a single
                house.
            kind: For ``create``: 'checklist' or 'inventory'.
            name: The new list's name, or the new name on ``update``.
            description: Description. An empty string clears it.
            icon: Pantry icon key, e.g. 'cart', 'basket', 'home', 'silverware'.
            color: Accent color as a hex string, e.g. '#4caf50'. An empty
                string clears it.
            sort_order: Position among the house's lists, lowest first.
            restock_checklist: Inventory only: name or ID of the checklist that
                items running low are added to, linking same-name items. An
                empty string unsets it.
            expiry_warning_days: Inventory only: days before its date that an
                item counts as expiring.
            stock_summary: Inventory only: send members a daily stock summary.
            item_defaults: What new items on the list start with.
        """
        look = _given(name=name, description=description, icon=icon, color=color)
        stock_settings = _given(
            restock_checklist=restock_checklist,
            expiryLeadDays=expiry_warning_days,
            stockSummary=stock_summary,
        )
        if action in ("create", "duplicate") and not name:
            raise MCPError(code=-1, message=f"Give the new list a name to {action}")
        if action != "create" and not pantry_list:
            raise MCPError(code=-1, message="Say which list")
        given = {*look, *stock_settings, *_given(o=sort_order, d=item_defaults)}
        if action not in ("create", "update") and given - {"name"}:
            raise MCPError(
                code=-1, message="Settings only go with actions 'create' and 'update'"
            )

        client = await get_client(ctx)
        house_id = await _house_id(client, house)
        list_id: int | None = None
        list_kind: ListKind = kind
        if action != "create" and pantry_list:
            list_id, list_kind = await _any_list(
                client, house_id, pantry_list, archived=action == "unarchive"
            )
        if stock_settings and list_kind != "inventory":
            raise MCPError(
                code=-1,
                message="restock_checklist, expiry_warning_days and stock_summary "
                "only go with an inventory",
            )
        # Resolved before anything is written, so a wrong name changes nothing.
        settings = _given(sortOrder=sort_order, **stock_settings)
        if (checklist := settings.pop("restock_checklist", None)) is not None:
            settings["restockChecklistId"] = (
                (await _house_and_list(client, str(house_id), checklist))[1]
                if checklist
                else 0
            )
        defaults: dict[str, dict[str, Any]] = {}
        if item_defaults is not None:
            # A new list has no categories or labels of its own yet: ID 0.
            names = _Names(client, house_id, list_id or 0)
            defaults = await _item_defaults(names, item_defaults, list_kind)

        with _pantry_errors(f"trying to {action} the {list_kind}"):
            if list_id is None:
                data = await client.pantry.create_list(house_id, look, kind=list_kind)
                list_id = data["id"]
            elif action == "duplicate":
                data = await client.pantry.duplicate_list(
                    house_id, list_id, name or "", kind=list_kind
                )
            elif action == "update":
                settings = {**look, **settings}
                if not settings and not defaults:
                    raise MCPError(code=-1, message="No settings given to update")
                data = {}
            else:
                data = await client.pantry.archive_list(
                    house_id, list_id, archived=action == "archive", kind=list_kind
                )
        with _pantry_errors(f"changing the settings of {list_kind} {list_id}"):
            if settings:
                data = await client.pantry.update_list(
                    house_id, list_id, settings, kind=list_kind
                )
            if defaults:
                data = await client.pantry.update_item_defaults(
                    house_id, list_id, defaults, kind=list_kind
                )
        return PantryListResponse(
            pantry_list=PantryListDetails.model_validate(
                {
                    **data,
                    "kind": list_kind,
                    "archived": data.get("archivedAt") is not None,
                }
            )
        )
