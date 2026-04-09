"""Gemini LLM integration for generating plain-language valuation explanations."""

import os
from collections.abc import AsyncGenerator

from google import genai

from .schemas import ExplanationResponse

GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3-flash-preview")

SYSTEM_PROMPT = """\
You are an expert at explaining property valuations in plain language.

The valuation model you are explaining works as follows:
1. For each property, the model finds the 10 most similar properties that \
have actually been sold recently (2016-2022). Similarity is primarily based \
on geographic proximity, with tie-breaking by floor level and side of the \
building (street-facing vs courtyard).
2. It computes a "base price" per square metre from the weighted average of \
those 10 comparable sales prices (closer neighbours get higher weight).
3. It then applies hedonic corrections: for each property characteristic \
(size, age, location, amenities, distances to points of interest, etc.) it \
calculates how the target property differs from the average of the comparison \
properties and adjusts the price per square metre accordingly. These \
corrections come from a linear regression model trained on all properties.
4. The final valuation = (base price per m² + sum of corrections) × \
residential area.

Your task: write a clear, 3-5 paragraph explanation of this specific \
property's valuation. Focus on:
- Why the valuation is what it is (which features matter most, positively \
and negatively).
- How the reconstructed valuation compares to the official 2022 valuation.
- What the comparison properties tell us about the local market.
- Any notable features driving the price up or down.

Use concrete numbers from the data provided. Avoid statistical jargon. \
Write for a homeowner with no data or statistics background.\
"""


def _build_user_prompt(data: ExplanationResponse) -> str:
    lines = [
        f"Property: {data.address} (BFE {data.bfe_number})",
        f"Residential area: {data.unit_area_residential} m²",
        "",
        "=== Valuations ===",
        f"Official 2022 valuation: {data.official_valuation_2022:,} DKK "
        f"({data.official_sqm_price:,.0f} DKK/m²)",
        f"Reconstructed valuation: {data.reconstructed_valuation:,} DKK "
        f"({data.reconstructed_sqm_price:,.0f} DKK/m²)",
        f"Difference: {data.difference_pct:+.2f}%",
        f"Neighbour base price: {data.neighbor_base_price_sqm:,.0f} DKK/m²",
        "",
        "=== Feature Contributions to Price (DKK/m²) ===",
    ]

    for c in data.contributions:
        val = f" ({c.value})" if c.value else ""
        sign = "+" if c.contribution_dkk >= 0 else ""
        lines.append(f"  {c.feature}{val}: {sign}{c.contribution_dkk:,.0f} DKK/m²")

    lines.append("")
    lines.append("=== 10 Comparison Properties ===")
    for i, n in enumerate(data.neighbors, 1):
        if n.adjusted_price_2022:
            sqm = f" ({n.sqm_price_2022:,.0f} DKK/m²)" if n.sqm_price_2022 else ""
            price = f"{n.adjusted_price_2022:,} DKK{sqm}"
        else:
            price = "No sale"
        lines.append(f"  {i}. {n.address} — Adj. 2022 price: {price}")

    # Key property details from the raw data dict
    key_fields = [
        "Construction Year", "Energy Label", "Floor", "Number of Rooms",
        "Number of Bathrooms", "Balcony Area (m²)", "Has Elevator",
        "Heating Installation", "Exterior Wall Material", "Roofing Material",
        "Distance to Metro (m)", "Distance to Train Station (m)",
        "Distance to Bus Stop (m)", "Distance to Coastline (m)",
        "Distance to Forest (m)", "Municipality Code", "City",
    ]
    details = []
    for field in key_fields:
        val = data.property_data.get(field, "")
        if val:
            details.append(f"  {field}: {val}")

    if details:
        lines.append("")
        lines.append("=== Key Property Details ===")
        lines.extend(details)

    return "\n".join(lines)


def _get_client() -> genai.Client:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable is not set")
    return genai.Client(api_key=api_key)


async def stream_narrative(data: ExplanationResponse) -> AsyncGenerator[str, None]:
    """Stream a plain-language explanation of the property valuation from Gemini."""
    client = _get_client()
    user_prompt = _build_user_prompt(data)

    response = await client.aio.models.generate_content_stream(
        model=GEMINI_MODEL,
        contents=user_prompt,
        config=genai.types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.7,
            max_output_tokens=4096,
        ),
    )
    async for chunk in response:
        if chunk.text:
            yield chunk.text
