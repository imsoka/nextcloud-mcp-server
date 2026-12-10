"""Pydantic models for Pantry app responses.

Pantry's item payload carries much more than a shopping list needs (prices,
restock links, custom fields, images). The models below declare the fields a
caller acts on and drop the rest, so a 200-item list stays readable.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .base import BaseResponse

# The actions of the three shopping-mode tools, kept as closed sets so the
# client sees the choices in the tool schema rather than guessing free text.
ShoppingAction = Literal["view", "start", "switch_store"]
ShoppingMarkAction = Literal["check", "uncheck", "skip", "restore"]
ShoppingFinishAction = Literal["review", "close", "cancel"]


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

    # A misspelled key fails validation instead of silently dropping a field.
    model_config = ConfigDict(extra="forbid")

    @field_validator("quantity", "category", mode="before")
    @classmethod
    def coerce_to_str(cls, v: object) -> object:
        """Accept ``3`` where Pantry stores the free-text string ``"3"``."""
        if isinstance(v, bool):
            msg = "boolean values are not valid here"
            raise ValueError(msg)
        if isinstance(v, (int, float)):
            return str(v)
        return v


class PantryPrice(BaseModel):
    """A price of an item, at one store or (``storeId`` null) anywhere."""

    storeId: int | None = Field(None, description="Store ID, or null for any store")
    priceType: str | None = Field(None, description="'set' or 'range'")
    priceMin: float | None = Field(None, description="Unit price (lower bound)")
    priceMax: float | None = Field(None, description="Upper bound of a range")
    priceCurrency: str | None = Field(None, description="Currency code, e.g. 'EUR'")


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
