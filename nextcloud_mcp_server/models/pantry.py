"""Pydantic models for Pantry app responses.

Pantry's item payload carries much more than a shopping list needs. The models
below declare the fields a caller acts on, leave the less common ones out of the
output while they are empty (``_detail``), and drop the rest, so a 200-item list
stays readable.
"""

from datetime import UTC, date, datetime
from typing import Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    computed_field,
    field_validator,
    model_validator,
)

from .base import BaseResponse

# The actions of the three shopping-mode tools, kept as closed sets so the
# client sees the choices in the tool schema rather than guessing free text.
ShoppingAction = Literal["view", "start", "switch_store"]
ShoppingMarkAction = Literal["check", "uncheck", "skip", "restore"]
ShoppingFinishAction = Literal["review", "close", "cancel"]
PantryListKind = Literal["checklist", "inventory"]
PantryListAction = Literal["create", "update", "duplicate", "archive", "unarchive"]
StockMode = Literal["count", "level"]
StockLevel = Literal["full", "low", "out"]


def _detail(description: str, **kwargs: Any) -> Any:
    """A field left out of the output while it is empty or false."""
    return Field(description=description, exclude_if=lambda v: not v, **kwargs)


class PantryHouse(BaseModel):
    """A Pantry house: the household that owns lists, categories and items."""

    id: int = Field(description="House ID")
    name: str = Field(description="House name")
    description: str | None = Field(None, description="House description")
    role: str | None = Field(None, description="The user's role in the house")
    isAdmin: bool | None = Field(None, description="Whether the user is a house admin")


class PantryList(BaseModel):
    """A Pantry checklist."""

    id: int = Field(description="List ID")
    houseId: int = Field(description="ID of the house the list belongs to")
    name: str = Field(description="List name")
    description: str | None = Field(None, description="List description")
    canEdit: bool | None = Field(None, description="Whether the user may edit it")


class PantryCategory(BaseModel):
    """An item category of a house."""

    id: int = Field(description="Category ID")
    name: str = Field(description="Category name")
    listId: int | None = Field(
        None, description="List the category is limited to, or null for the whole house"
    )


class PantryPrice(BaseModel):
    """A price of an item, at one store or (``storeId`` null) anywhere."""

    storeId: int | None = Field(None, description="Store ID, or null for any store")
    priceType: str | None = Field(None, description="'set' or 'range'")
    priceMin: float | None = Field(None, description="Unit price (lower bound)")
    priceMax: float | None = Field(None, description="Upper bound of a range")
    priceCurrency: str | None = Field(None, description="Currency code, e.g. 'EUR'")


class PantryStockLink(BaseModel):
    """The other side of a link between a checklist item and a stock item."""

    itemId: int = Field(description="Item ID")
    name: str = Field(description="Item name")
    listId: int = Field(description="ID of the list the item is on")
    listName: str = Field(description="Name of that list")
    state: str | None = _detail(
        "For a checklist item: open, checked, archived or trashed", default=None
    )


class PantryItem(BaseModel):
    """An item on a Pantry checklist."""

    id: int = Field(description="Item ID")
    listId: int = Field(description="ID of the list the item is on")
    name: str = Field(description="Item name")
    quantity: str | None = Field(None, description="Free-text quantity, e.g. '200 g'")
    description: str | None = Field(None, description="Free-text description")
    categoryId: int | None = Field(None, description="Category ID, if any")
    done: bool = Field(default=False, description="Whether the item is checked off")
    doneBy: str | None = Field(None, description="UID of who checked it off")
    addedBy: str | None = Field(None, description="UID of who added it")
    storeIds: list[int] = _detail(
        "Stores it is bought at; absent = any", default_factory=list
    )
    labelIds: list[int] = _detail("Its labels", default_factory=list)
    prices: list[PantryPrice] = _detail("Its prices", default_factory=list)
    barcode: str | None = _detail("Barcode (EAN/UPC)", default=None)
    rrule: str | None = _detail("RRULE it reopens by", default=None)
    repeatFromCompletion: bool = _detail(
        "Whether rrule counts from when it was checked off", default=False
    )
    deleteOnDone: bool = _detail(
        "Whether checking it off deletes it (Pantry's 'Once')", default=False
    )
    imageFileId: int | None = _detail("File ID of its image", default=None)
    quantityPinned: bool = _detail(
        "Whether the quantity was set by hand, so stock leaves it alone",
        default=False,
    )
    restocks: list[PantryStockLink] = _detail(
        "Inventory items that checking this off restocks", default_factory=list
    )


class PantryItemInput(BaseModel):
    """One item as an MCP caller supplies it to ``nc_pantry_add_items``."""

    # Pantry's own column limits, so a long value fails here with its field name.
    name: str = Field(
        min_length=1, max_length=255, description="Item name, e.g. 'milk'"
    )
    quantity: str | None = Field(
        None,
        max_length=64,
        description="Free-text quantity, unit included, e.g. '2' or '200 g'",
    )
    category: str | None = Field(
        None,
        description=(
            "Category name or ID from nc_pantry_list_categories. Leave it unset "
            "when unsure"
        ),
    )
    description: str | None = Field(None, description="Optional note on the item")
    stores: list[str] | None = Field(
        None, description="Names or IDs of the stores it is bought at"
    )
    labels: list[str] | None = Field(None, description="Label names or IDs")
    barcode: str | None = Field(None, description="Barcode (EAN/UPC)")

    # A misspelled key fails validation instead of silently dropping a field.
    model_config = ConfigDict(extra="forbid")

    @field_validator(
        "quantity",
        "category",
        "barcode",
        "target",
        "reorder_point",
        mode="before",
        check_fields=False,  # the last two are PantryStockInput's
    )
    @classmethod
    def coerce_to_str(cls, v: object) -> object:
        """Accept ``3`` where Pantry stores the free-text string ``"3"``."""
        if isinstance(v, bool):
            msg = "boolean values are not valid here"
            raise ValueError(msg)
        if isinstance(v, (int, float)):
            return str(v)
        return v


class PantryChecklistItemInput(PantryItemInput):
    """An item for a checklist: adds how it repeats."""

    rrule: str | None = Field(
        None, description="RFC 5545 RRULE it reopens by, e.g. 'FREQ=WEEKLY'"
    )
    repeat_from_completion: bool | None = Field(
        None, description="Count rrule from when it is checked off"
    )
    delete_on_done: bool | None = Field(
        None, description="Delete it when it is checked off (a one-off)"
    )


class PantryStockInput(PantryItemInput):
    """One item as an MCP caller supplies it to ``nc_pantry_add_stock_items``."""

    quantity: str | None = Field(
        None,
        max_length=64,
        description=(
            "Counted item: how much is on hand, unit included, e.g. '4 eggs' "
            "(starts at target when omitted). Level item: the amount to buy "
            "when it runs low, e.g. '1 kg'"
        ),
    )
    stock_mode: StockMode | None = Field(
        None,
        description=(
            "'count' (default) for things you count; 'level' for full/low/out, "
            "e.g. flour or spices"
        ),
    )
    stock_level: StockLevel | None = Field(None, description="For a level item")
    target: str | None = Field(
        None, max_length=64, description="Counted item: how much to have when full"
    )
    reorder_point: str | None = Field(
        None,
        max_length=64,
        description="Counted item: low at or below this (default: below target)",
    )
    expires_on: date | None = Field(None, description="Last day it is good")
    shelf_life_days: int | None = Field(
        None,
        ge=1,
        le=36500,
        description="Days it keeps. Every restock renews the expiry date by it",
    )


class PantryStockItem(BaseModel):
    """An item of an inventory: how much there is at home."""

    id: int = Field(description="Item ID")
    listId: int = Field(description="ID of the inventory the item is in")
    name: str = Field(description="Item name")
    stockMode: StockMode = Field(description="'count', or 'level' (full/low/out)")
    quantity: str | None = Field(
        None,
        description="On hand for a counted item, amount to buy for a level item",
    )
    stockLevel: StockLevel | None = Field(None, description="For a level item only")
    target: str | None = Field(None, description="How much to have when full")
    stockStatus: str = Field(
        description=(
            "ok, low, out, or uncounted (no number in the quantity or the target)"
        )
    )
    shortfall: str | None = _detail("What to buy to restock it", default=None)
    reorderPoint: str | None = _detail("Low at or below this", default=None)
    expiryStatus: str = Field("none", description="none, ok, expiring or expired")
    expiresAt: int | None = Field(None, exclude=True)
    shelfLifeDays: int | None = _detail("Days it keeps", default=None)
    description: str | None = _detail("Free-text description", default=None)
    categoryId: int | None = Field(None, description="Category ID, if any")
    storeIds: list[int] = _detail("Stores it is bought at", default_factory=list)
    labelIds: list[int] = _detail("Its labels", default_factory=list)
    prices: list[PantryPrice] = _detail("Its prices", default_factory=list)
    barcode: str | None = _detail("Barcode (EAN/UPC)", default=None)
    imageFileId: int | None = _detail("File ID of its image", default=None)
    autoLink: bool = Field(
        default=True,
        description="Whether it is linked by name to its restock checklist",
    )
    stockLink: PantryStockLink | None = Field(
        None, description="The checklist item that restocks it, if linked"
    )
    linkCandidates: list[PantryStockLink] = _detail(
        "Same-name checklist items, when several match and none is linked",
        default_factory=list,
    )

    @model_validator(mode="after")
    def level_only_when_tracked_by_level(self) -> Self:
        """Pantry reports 'full' for counted items too, which would mislead."""
        if self.stockMode != "level":
            self.stockLevel = None
        return self

    @computed_field(description="Last day it is good, if it expires")
    @property
    def expires_on(self) -> date | None:
        if self.expiresAt is None:
            return None
        # A midnight in whatever timezone set it: rounding finds its day, as
        # Pantry does.
        return datetime.fromtimestamp(self.expiresAt + 43200, UTC).date()


class PantryStockChange(BaseModel):
    """One amount used up or added, for ``nc_pantry_adjust_stock``."""

    item: str = Field(min_length=1, description="Item name or ID")
    change: float = Field(
        description="Amount to add; negative when used up, e.g. -2",
        allow_inf_nan=False,
    )
    inventory: str | None = Field(
        None, description="Inventory name or ID, when several have the item"
    )

    model_config = ConfigDict(extra="forbid")

    @field_validator("item", "inventory", mode="before")
    @classmethod
    def coerce_id(cls, v: object) -> object:
        """Accept an ID given as a number."""
        if isinstance(v, int) and not isinstance(v, bool):
            return str(v)
        return v


class PantryLabel(BaseModel):
    """An item label of a house."""

    id: int = Field(description="Label ID")
    name: str = Field(description="Label name")
    listId: int | None = Field(
        None, description="List the label is limited to, or null for the whole house"
    )


class PantryInventory(PantryList):
    """A Pantry inventory: a place at home whose stock is tracked."""

    needsRestock: int = Field(0, description="Items low, out, expiring or expired")
    restockChecklistId: int | None = Field(
        None, description="Checklist that low items are added to, if set"
    )
    expiryLeadDays: int | None = Field(
        None, description="Days before its date an item counts as expiring"
    )


class PantryListDetails(PantryList):
    """A checklist or inventory with its settings."""

    kind: PantryListKind = Field(description="'checklist' or 'inventory'")
    icon: str | None = Field(None, description="Icon key")
    color: str | None = Field(None, description="Accent color")
    archived: bool = Field(default=False, description="Whether it is archived")
    itemDefaults: dict[str, Any] | None = Field(
        None, description="What new items start with, by field"
    )
    restockChecklistId: int | None = _detail(
        "Inventory: checklist that low items are added to", default=None
    )
    expiryLeadDays: int | None = _detail(
        "Inventory: days before its date an item counts as expiring", default=None
    )
    stockSummary: bool = _detail(
        "Inventory: whether members get a daily stock summary", default=False
    )


ItemDefaultKey = Literal[
    "category",
    "stores",
    "labels",
    "quantity",
    "recurrence",
    "stock_mode",
    "target",
    "reorder_point",
    "shelf_life_days",
]


class PantryDefaultsInput(BaseModel):
    """What new items on a list start with. Fields left out are not changed."""

    category: str | None = Field(None, description="Category name or ID")
    stores: list[str] | None = Field(None, description="Store names or IDs")
    labels: list[str] | None = Field(None, description="Label names or IDs")
    quantity: str | None = Field(None, max_length=64, description="Quantity")
    rrule: str | None = Field(
        None, description="Checklist: RRULE new items repeat by, e.g. 'FREQ=WEEKLY'"
    )
    delete_on_done: bool | None = Field(
        None, description="Checklist: new items are one-offs, deleted when checked"
    )
    stock_mode: StockMode | None = Field(None, description="Inventory: stock mode")
    target: str | None = Field(None, max_length=64, description="Inventory: target")
    reorder_point: str | None = Field(
        None, max_length=64, description="Inventory: reorder point"
    )
    shelf_life_days: int | None = Field(
        None, ge=1, le=36500, description="Inventory: days new items keep"
    )
    remember: list[
        Literal["category", "stores", "labels", "recurrence", "stock_mode"]
    ] = Field(
        default_factory=list,
        description="Fields that start as they were on the last item added",
    )
    clear: list[ItemDefaultKey] = Field(
        default_factory=list, description="Fields to leave without a default"
    )

    model_config = ConfigDict(extra="forbid")


class PantryStore(BaseModel):
    """A store of a house, where items can be bought."""

    id: int = Field(description="Store ID")
    name: str = Field(description="Store name")
    brand: str | None = Field(None, description="Store brand")
    location: str | None = Field(None, description="Where the store is")


class PantryShoppingItem(PantryItem):
    """An item as shopping mode shows it: with its stores and prices."""

    storeIds: list[int] = Field(
        default_factory=list, description="Stores it is bought at; empty = any"
    )
    prices: list[PantryPrice] = Field(default_factory=list, description="Its prices")


class PantryTripStore(BaseModel):
    """A store on a shopping trip, in visiting order."""

    storeId: int = Field(description="Store ID")
    name: str | None = Field(None, description="Store name")
    billedTotal: float | None = Field(None, description="Amount paid at this store")
    billedCurrency: str | None = Field(None, description="Currency of billedTotal")


class PantryShoppingTrip(BaseModel):
    """A shopping session (trip) in Pantry's shopping mode."""

    id: int = Field(description="Session ID")
    houseId: int = Field(description="House the trip is in")
    listIds: list[int] = Field(default_factory=list, description="Checklists shopped")
    activeStoreId: int | None = Field(None, description="Store being shopped now")
    allStores: bool = Field(
        default=False, description="Whether every store is shopped as one list"
    )
    includeUnassigned: bool = Field(
        default=True, description="Whether items with no store are included"
    )
    stores: list[PantryTripStore] = Field(
        default_factory=list, description="Stores of the trip, in visiting order"
    )
    billedTotal: float | None = Field(None, description="Amount paid for the trip")
    billedCurrency: str | None = Field(None, description="Currency of billedTotal")


class ShoppingMarkInput(BaseModel):
    """One item to act on during a shopping trip."""

    item: str = Field(
        min_length=1,
        max_length=255,  # Pantry's name column, for items add_missing creates
        description="Item name (as on the list) or item ID",
    )
    price: float | None = Field(
        None,
        ge=0,
        description=(
            "Unit price seen on the shelf. Only with action 'check'; saved as "
            "the item's price at the active store"
        ),
    )

    model_config = ConfigDict(extra="forbid")

    @field_validator("item", mode="before")
    @classmethod
    def coerce_id(cls, v: object) -> object:
        """Accept an item ID given as a number."""
        if isinstance(v, int) and not isinstance(v, bool):
            return str(v)
        return v


class ShoppingPaidInput(BaseModel):
    """An amount actually paid when finishing a trip."""

    amount: float = Field(ge=0, description="Amount paid")
    store: str | None = Field(
        None,
        description=(
            "Store name or ID it was paid at. Omit for the whole trip (or for "
            "the only store of a one-store trip)"
        ),
    )

    model_config = ConfigDict(extra="forbid")


class PantryEstimate(BaseModel):
    """An estimated total in one currency (min = max unless prices are ranges)."""

    currency: str = Field(description="Currency code; empty when unknown")
    min: float = Field(description="Lowest estimate")
    max: float = Field(description="Highest estimate")


class PantryReviewStore(BaseModel):
    """What was checked at one store of a trip."""

    store_id: int | None = Field(None, description="Store ID, or null for none")
    store_name: str | None = Field(None, description="Store name")
    items: list[PantryShoppingItem] = Field(description="Items checked there")
    estimate: list[PantryEstimate] = Field(description="Estimated total by currency")
    no_price_count: int = Field(description="Items checked there without a price")
    paid: float | None = Field(None, description="Amount paid there, if recorded")
    paid_currency: str | None = Field(None, description="Currency of paid")


# Response models for MCP tools


class ListPantryHousesResponse(BaseResponse):
    """Response model for listing houses."""

    houses: list[PantryHouse] = Field(description="Houses the user belongs to")
    total_count: int = Field(description="Number of houses returned")


class ListPantryListsResponse(BaseResponse):
    """Response model for listing the checklists of a house."""

    house_id: int = Field(description="ID of the house")
    lists: list[PantryList] = Field(description="Active checklists of the house")
    total_count: int = Field(description="Number of lists returned")


class ListPantryCategoriesResponse(BaseResponse):
    """Response model for listing the categories of a house."""

    house_id: int = Field(description="ID of the house")
    categories: list[PantryCategory] = Field(description="Categories of the house")
    total_count: int = Field(description="Number of categories returned")


class ListPantryStoresAndLabelsResponse(BaseResponse):
    """Response model for listing the stores and labels of a house."""

    house_id: int = Field(description="ID of the house")
    stores: list[PantryStore] = Field(description="Stores of the house")
    labels: list[PantryLabel] = Field(description="Item labels of the house")


class ListPantryInventoriesResponse(BaseResponse):
    """Response model for listing the inventories of a house."""

    house_id: int = Field(description="ID of the house")
    inventories: list[PantryInventory] = Field(description="Active inventories")
    total_count: int = Field(description="Number of inventories returned")


class PantryListResponse(BaseResponse):
    """Response model for an action on a checklist or inventory."""

    pantry_list: PantryListDetails = Field(description="The list after the action")


class PantryStockResponse(BaseResponse):
    """Response model for listing stock."""

    house_id: int = Field(description="ID of the house")
    items: list[PantryStockItem] = Field(description="Stock items")
    total_count: int = Field(description="Number of items returned")


class AddPantryStockResponse(BaseResponse):
    """Response model for adding items to an inventory."""

    house_id: int = Field(description="ID of the house")
    list_id: int = Field(description="ID of the inventory")
    added: list[PantryStockItem] = Field(description="Items created")
    skipped: list[PantryStockItem] = Field(
        description="Items already in the inventory, left untouched"
    )


class PantryStockItemResponse(BaseResponse):
    """Response model for a single stock item."""

    item: PantryStockItem = Field(description="The item")


class AdjustPantryStockResponse(BaseResponse):
    """Response model for using up or adding stock."""

    house_id: int = Field(description="ID of the house")
    items: list[PantryStockItem] = Field(description="The items after the change")
    not_changed: list[str] = Field(
        default_factory=list, description="Changes not made, each with the reason"
    )


class MovePantryItemsResponse(BaseResponse):
    """Response model for moving or copying items to another list."""

    house_id: int = Field(description="ID of the house")
    list_id: int = Field(description="ID of the destination list")
    moved_ids: list[int] = Field(description="IDs given that were moved or copied")
    skipped_ids: list[int] = Field(description="IDs Pantry did not act on")


class PantryItemImageResponse(BaseResponse):
    """Response model for setting or clearing an item's image."""

    item_id: int = Field(description="Item ID")
    image_file_id: int | None = Field(None, description="File ID of the image, if any")


class ListPantryItemsResponse(BaseResponse):
    """Response model for listing the items on a checklist."""

    house_id: int = Field(description="ID of the house")
    list_id: int = Field(description="ID of the list")
    items: list[PantryItem] = Field(description="Items on the list")
    total_count: int = Field(description="Number of items returned")


class AddPantryItemsResponse(BaseResponse):
    """Response model for adding several items to a checklist."""

    house_id: int = Field(description="ID of the house")
    list_id: int = Field(description="ID of the list")
    added: list[PantryItem] = Field(description="Items created")
    reopened: list[PantryItem] = Field(
        description="Items that were already on the list as done and were unchecked"
    )
    skipped: list[PantryItem] = Field(
        description="Items already pending on the list, left untouched"
    )


class PantryItemResponse(BaseResponse):
    """Response model for a single item."""

    item: PantryItem = Field(description="The item")


class PantryItemsResponse(BaseResponse):
    """Response model for an action on several items."""

    house_id: int = Field(description="ID of the house")
    items: list[PantryItem] = Field(description="The items after the action")
    skipped_ids: list[int] = Field(
        default_factory=list, description="IDs Pantry did not act on"
    )


class RemovePantryItemsResponse(BaseResponse):
    """Response model for moving items to the trash."""

    house_id: int = Field(description="ID of the house")
    removed_ids: list[int] = Field(description="IDs moved to the house trash")
    skipped_ids: list[int] = Field(description="IDs Pantry did not remove")


class PantryShoppingResponse(BaseResponse):
    """Response model for viewing, starting or moving a shopping trip."""

    active: bool = Field(description="Whether a shopping trip is open")
    resumed: bool = Field(
        default=False,
        description="True when 'start' found a trip already open and returned it",
    )
    house_id: int | None = Field(None, description="ID of the house")
    trip: PantryShoppingTrip | None = Field(None, description="The open trip")
    active_store: PantryStore | None = Field(
        None, description="Store being shopped now, if the trip has one"
    )
    to_buy: list[PantryShoppingItem] = Field(
        default_factory=list,
        description="Items still to buy at the active store (all, with no store)",
    )
    skipped: list[PantryShoppingItem] = Field(
        default_factory=list, description="Items skipped on this trip"
    )
    stores: list[PantryStore] = Field(
        default_factory=list,
        description="The house's stores, to choose from when starting a trip",
    )


class PantryShoppingMarkResponse(BaseResponse):
    """Response model for checking, unchecking, skipping or restoring items."""

    house_id: int = Field(description="ID of the house")
    trip_id: int = Field(description="ID of the shopping trip")
    action: ShoppingMarkAction = Field(description="What was done to the items")
    items: list[PantryShoppingItem] = Field(description="Items acted on")
    priced: list[int] = Field(
        default_factory=list, description="IDs of the items whose price was saved"
    )
    price_store_id: int | None = Field(
        None, description="Store the prices were saved for (null = any store)"
    )
    added_ids: list[int] = Field(
        default_factory=list,
        description="IDs of the items added to a checklist by add_missing",
    )
    not_found: list[str] = Field(
        default_factory=list,
        description="Items that could not be matched, each with the reason",
    )
    remaining_count: int = Field(description="Items still to buy at the active store")


class PantryShoppingFinishResponse(BaseResponse):
    """Response model for reviewing, closing or cancelling a shopping trip."""

    house_id: int = Field(description="ID of the house")
    trip_id: int = Field(description="ID of the shopping trip")
    status: Literal["open", "closed", "cancelled"] = Field(
        description="State of the trip after the action"
    )
    stores: list[PantryReviewStore] = Field(
        default_factory=list, description="What was checked, store by store"
    )
    grand_total: list[PantryEstimate] = Field(
        default_factory=list, description="Estimated total of the trip by currency"
    )
    unchecked_count: int = Field(
        default=0, description="Items in scope that were not checked"
    )
    paid: float | None = Field(None, description="Amount paid for the whole trip")
    paid_currency: str | None = Field(None, description="Currency of paid")
