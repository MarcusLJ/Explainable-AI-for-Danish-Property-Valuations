"""Pydantic response models for the property explanation API."""

from pydantic import BaseModel


class FeatureContribution(BaseModel):
    feature: str
    value: str
    contribution_dkk: float


class ExplanationResponse(BaseModel):
    bfe_number: int
    official_valuation_2022: int
    reconstructed_valuation: int
    official_sqm_price: float
    reconstructed_sqm_price: float
    difference_pct: float
    neighbor_base_price_sqm: float
    unit_area_residential: int
    contributions: list[FeatureContribution]
