"""Pydantic response models for the property explanation API."""

from pydantic import BaseModel


class FeatureContribution(BaseModel):
    feature: str
    value: str
    contribution_dkk: float


class Neighbor(BaseModel):
    bfe_number: int
    address: str
    sales_price: int | None
    trade_date: str | None
    adjusted_price_2022: int | None
    sqm_price_2022: float | None


class ExplanationResponse(BaseModel):
    bfe_number: int
    address: str
    official_valuation_2022: int
    reconstructed_valuation: int
    official_sqm_price: float
    reconstructed_sqm_price: float
    difference_pct: float
    neighbor_base_price_sqm: float
    unit_area_residential: int
    contributions: list[FeatureContribution]
    neighbors: list[Neighbor]
    property_data: dict[str, str]
