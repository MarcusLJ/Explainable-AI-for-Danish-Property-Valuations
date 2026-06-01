"""Core explanation logic for the hybrid valuation model."""

import joblib
import numpy as np

from models._shared import rerank_neighbors
from .schemas import ExplanationResponse, FeatureContribution, Neighbor

# Fallback constants for older artifacts that don't carry k_neighbors / query_k.
_FALLBACK_K_NEIGHBORS = 10
_FALLBACK_QUERY_K = 50

# ---------------------------------------------------------------------------
# Human-readable display names for features
# ---------------------------------------------------------------------------
FEATURE_DISPLAY_NAMES = {
    # Geographic
    "centroid_lat": "Latitude",
    "centroid_lon": "Longitude",
    "lat_lon": "Location (lat x lon interaction)",
    # Building age / year
    "construction_year": "Construction Year",
    "rebuilding_year": "Rebuilding Year",
    "age": "Building Age",
    "age_sq": "Building Age (squared)",
    # Size
    "unit_area_residential": "Residential Area (m\u00b2)",
    "m2_area_sq": "Residential Area (squared)",
    "m2_area_log": "Residential Area (log)",
    "cadastre_registered_area": "Cadastre Registered Area",
    "number_rooms": "Number of Rooms",
    "number_bathrooms": "Number of Bathrooms",
    "number_flushing_toilets": "Number of Toilets",
    "balcony_area": "Balcony Area (m\u00b2)",
    "area_common_access_share": "Common Access Share Area",
    # Building structure
    "number_floors": "Number of Floors",
    "number_units_in_building": "Units in Building",
    "unit_floor": "Floor Number",
    # Planning
    "zip_code": "Zip Code",
    "plan_max_floors": "Max Allowed Floors (plan)",
    "plan_max_constructed_percentage_area": "Max Built Percentage (plan)",
    # Transport POI
    "dist_bus_m": "Distance to Bus Stop (m)",
    "dist_metro_m": "Distance to Metro (m)",
    "dist_motorway_entrance_m": "Distance to Motorway (m)",
    "dist_train_m": "Distance to Train Station (m)",
    # Nature POI
    "dist_coastline_m": "Distance to Coastline (m)",
    "dist_forest_m": "Distance to Forest (m)",
    "dist_lake_m": "Distance to Lake (m)",
    "dist_waterway_m": "Distance to Waterway (m)",
    # Nuisance POI
    "dist_high_voltage_line_m": "Distance to High Voltage Line (m)",
    "dist_railway_track_m": "Distance to Railway Track (m)",
    "dist_wind_turbine_m": "Distance to Wind Turbine (m)",
    # Traffic POI
    "dist_traffic_count_m": "Distance to Traffic Counter (m)",
    "dist_traffic_noise_m": "Distance to Traffic Noise (m)",
    # Categorical (collapsed display names)
    "plan_usage_general": "Plan Usage Category",
    "material_exterior_wall": "Exterior Wall Material",
    "material_roofing": "Roofing Material",
    "heating_installation": "Heating Installation",
    "heating_medium": "Heating Medium",
    "heating_supplementary": "Supplementary Heating",
    "has_elevator": "Has Elevator",
    "slks_preserved": "Heritage Preserved",
    "slks_conservation_value": "Heritage Conservation Value",
    "slks_preservation_status": "Heritage Preservation Status",
    "facilities_kitchen": "Kitchen Facilities",
    "facilities_toilet": "Toilet Facilities",
    "facilities_shower": "Shower Facilities",
    "municipality_code": "Municipality",
    "region_code": "Region",
    "energy_label": "Energy Label",
    "building_usage": "Building Usage (Parcelhus / Rækkehus)",
    # SFE-specific size / land
    "weighted_area": "Weighted Area (m²)",
    "weighted_area_sq": "Weighted Area (squared)",
    "weighted_area_log": "Weighted Area (log)",
    "land_area": "Plot Area / Grundareal (m²)",
    "land_area_log": "Plot Area (log)",
    "area_basement": "Basement Area (m²)",
    "area_legal_residential_basement": "Basement — Approved for Residential (m²)",
    "area_utilized_attic": "Utilised Attic Area (m²)",
    "area_unused_attic": "Unused Attic Area (m²)",
    # Per-usage aggregated auxiliary buildings (SFE features) — BBR codes:
    "aux_area_anneks": "Anneks (BBR 185) Area (m²)",
    "aux_area_helaars_other": "Anden helårsbeboelse (BBR 190) Area (m²)",
    "aux_area_workshop": "Værksted / Workshop (BBR 223) Area (m²)",
    "aux_area_garage": "Garage (BBR 910) Area (m²)",
    "aux_area_carport": "Carport (BBR 920) Area (m²)",
    "aux_area_shed": "Udhus / Shed (BBR 930) Area (m²)",
    "aux_area_greenhouse": "Drivhus / Greenhouse (BBR 940) Area (m²)",
    "aux_area_canopy": "Fritliggende overdækning / Canopy (BBR 950) Area (m²)",
    "aux_area_conservatory": "Fritliggende udestue / Conservatory (BBR 960) Area (m²)",
    "aux_area_agricultural": "Tiloversbleven landbrugsbygning / Surplus agric. (BBR 970) Area (m²)",
    "aux_area_dilapidated": "Faldefærdig bygning / Dilapidated (BBR 990) Area (m²)",
}

# ---------------------------------------------------------------------------
# BBR categorical code → human label (Danish, with English in parens).
# These are the codes the user provided; consulted by both the contribution
# panel (so the "value" column reads "5 - Træ (Wood)" instead of "5") and the
# raw-variables view.
# ---------------------------------------------------------------------------
CATEGORICAL_CODE_LABELS: dict[str, dict[int, str]] = {
    "material_exterior_wall": {
        1: "1 - Mursten (Brick)",
        2: "2 - Letbetonsten (Lightweight concrete blocks)",
        3: "3 - Fibercement herunder asbest (Fibre cement incl. asbestos)",
        4: "4 - Bindingsværk (Timber framing)",
        5: "5 - Træ (Wood)",
        6: "6 - Betonelementer (Precast concrete elements)",
        8: "8 - Metal (Metal)",
        10: "10 - Fibercement uden asbest (Fibre cement without asbestos)",
        11: "11 - Plastmaterialer (Plastic materials)",
        12: "12 - Glas (Glass)",
        80: "80 - Ingen (None)",
        90: "90 - Andet materiale (Other material)",
    },
    "material_roofing": {
        1: "1 - Tagpap med lille hældning (Bitumen roof, low slope)",
        2: "2 - Tagpap med stor hældning (Bitumen roof, steep slope)",
        3: "3 - Fibercement herunder asbest (Fibre cement incl. asbestos)",
        4: "4 - Betontagsten (Concrete roof tiles)",
        5: "5 - Tegl (Clay tiles)",
        6: "6 - Metal (Metal)",
        7: "7 - Stråtag (Thatched roof)",
        10: "10 - Fibercement uden asbest (Fibre cement without asbestos)",
        11: "11 - Plastmaterialer (Plastic materials)",
        12: "12 - Glas (Glass)",
        20: "20 - Levende tage (Green / living roof)",
        90: "90 - Andet materiale (Other material)",
    },
    "heating_installation": {
        1: "1 - Fjernvarme/blokvarme (District / block heating)",
        2: "2 - Centralvarme med én fyringsenhed (Central heating, one boiler)",
        3: "3 - Ovn til fast og flydende brændsel (Stove, solid/liquid fuel)",
        5: "5 - Varmepumpe (Heat pump)",
        6: "6 - Centralvarme med to fyringsenheder (Central heating, two boilers)",
        7: "7 - Elvarme (Electric heating)",
        8: "8 - Gasradiator (Gas radiator)",
        9: "9 - Ingen varmeinstallation (No heating installation)",
        99: "99 - Blandet (Mixed)",
    },
    "heating_medium": {
        1: "1 - Elektricitet (Electricity)",
        2: "2 - Gasværksgas (Town gas)",
        3: "3 - Flydende brændsel (Liquid fuel)",
        4: "4 - Fast brændsel (Solid fuel)",
        6: "6 - Halm (Straw)",
        7: "7 - Naturgas (Natural gas)",
        9: "9 - Andet (Other)",
    },
    "heating_supplementary": {
        0: "0 - Ikke oplyst (Not specified)",
        1: "1 - Varmepumpe (Heat pump)",
        2: "2 - Brændeovne og lignende med skorsten (Wood-burning stove w/ chimney)",
        3: "3 - Biopejse og lignende uden skorsten (Bio fireplace, no chimney)",
        4: "4 - Solpaneler (Solar panels)",
        5: "5 - Pejs (Fireplace)",
        6: "6 - Gasradiator (Gas radiator)",
        7: "7 - Elvarme (Electric heating)",
        10: "10 - Biogasanlæg (Biogas installation)",
        80: "80 - Andet (Other)",
        90: "90 - (UDFASES) Bygningen har ingen supplerende varme (deprecated: none)",
    },
}


def _label_categorical(col: str, val) -> str | None:
    """Return the labeled string for a BBR categorical code, or None.

    `None` means "no label available — fall back to the existing display."
    """
    if col not in CATEGORICAL_CODE_LABELS:
        return None
    if val is None:
        return None
    if isinstance(val, float):
        if np.isnan(val):
            return None
        if val != int(val):
            return None
        val = int(val)
    try:
        code = int(val)
    except (TypeError, ValueError):
        return None
    return CATEGORICAL_CODE_LABELS[col].get(code)


# ---------------------------------------------------------------------------
# Feature groups: derived features that should be summed into one entry
# ---------------------------------------------------------------------------
FEATURE_GROUPS = {
    # Condominium-side residential area group
    "unit_area_residential": "Residential Area",
    "m2_area_sq": "Residential Area",
    "m2_area_log": "Residential Area",
    # SFE-side weighted area group
    "weighted_area": "Weighted Area",
    "weighted_area_sq": "Weighted Area",
    "weighted_area_log": "Weighted Area",
    # SFE-side living-area components — fold into "Weighted Area" group so the
    # weighted_area headline absorbs all the size-related signal in one row.
    "area_building_residential": "Weighted Area",
    "area_utilized_attic": "Weighted Area",
    "area_unused_attic": "Weighted Area",
    "area_basement": "Weighted Area",
    "area_legal_residential_basement": "Weighted Area",
    # SFE-side plot-area group (avoid the duplicate Plot Area row)
    "land_area": "Plot Area",
    "land_area_log": "Plot Area",
    # Shared
    "age": "Construction Year",
    "age_sq": "Construction Year",
    "construction_year": "Construction Year",
    "centroid_lat": "Location",
    "centroid_lon": "Location",
    "lat_lon": "Location",
}

# For each group, which feature provides the display value
FEATURE_GROUP_VALUE_SOURCE = {
    "Residential Area": "unit_area_residential",  # condo path stays unchanged
    "Weighted Area": "weighted_area",
    "Plot Area": "land_area",
    "Construction Year": "construction_year",
    "Location": None,  # special: show "lat, lon"
}

# ---------------------------------------------------------------------------
# Display names for raw property data columns
# ---------------------------------------------------------------------------
RAW_DISPLAY_NAMES = {
    "bfe_number": "BFE Number",
    "address": "Address",
    "municipality_code": "Municipality Code",
    "zip_code": "Zip Code",
    "zip_name": "City",
    "centroid_lat": "Latitude",
    "centroid_lon": "Longitude",
    "construction_year": "Construction Year",
    "energy_label": "Energy Label",
    "cadastre_registered_area": "Cadastre Area (m\u00b2)",
    "rebuilding_year": "Rebuilding Year",
    "material_exterior_wall": "Exterior Wall Material",
    "material_roofing": "Roofing Material",
    "number_floors": "Number of Floors",
    "heating_installation": "Heating Installation",
    "heating_supplementary": "Supplementary Heating",
    "number_units_in_building": "Units in Building",
    "has_elevator": "Has Elevator",
    "slks_preserved": "Heritage Preserved",
    "slks_conservation_value": "Heritage Conservation Value",
    "slks_preservation_status": "Heritage Preservation Status",
    "unit_area_residential": "Residential Area (m\u00b2)",
    "number_rooms": "Number of Rooms",
    "facilities_kitchen": "Kitchen Facilities",
    "number_bathrooms": "Number of Bathrooms",
    "number_flushing_toilets": "Number of Toilets",
    "balcony_area": "Balcony Area (m\u00b2)",
    "area_common_access_share": "Common Access Share (m\u00b2)",
    "unit_floor": "Floor",
    "plan_usage_general": "Plan Usage Category",
    "plan_max_floors": "Max Allowed Floors",
    "plan_max_constructed_percentage_area": "Max Built Percentage (%)",
    "property_value_preliminary_2022": "Official Valuation 2022 (DKK)",
    "land_value_preliminary_2022": "Land Value 2022 (DKK)",
    "property_value_preliminary_2024": "Official Valuation 2024 (DKK)",
    "land_value_preliminary_2024": "Land Value 2024 (DKK)",
    # Distance / POI
    "dist_bus_m": "Distance to Bus Stop (m)",
    "dist_metro_m": "Distance to Metro (m)",
    "dist_motorway_entrance_m": "Distance to Motorway (m)",
    "dist_train_m": "Distance to Train Station (m)",
    "dist_coastline_m": "Distance to Coastline (m)",
    "dist_forest_m": "Distance to Forest (m)",
    "dist_lake_m": "Distance to Lake (m)",
    "dist_waterway_m": "Distance to Waterway (m)",
    "dist_high_voltage_line_m": "Distance to High Voltage Line (m)",
    "dist_railway_track_m": "Distance to Railway Track (m)",
    "dist_wind_turbine_m": "Distance to Wind Turbine (m)",
    "dist_traffic_count_m": "Distance to Traffic Counter (m)",
    "dist_traffic_noise_m": "Distance to Traffic Noise (m)",
    # Sales data
    "sales_price": "Actual Sales Price (DKK)",
    "trade_date": "Trade Date",
    "price_2022": "Adjusted Price 2022 (DKK)",
    "square_meter_price_2022": "Sales Price per m\u00b2 (DKK)",
    "area_square_meter_price_2022": "Area Avg. Price per m\u00b2 (DKK)",
    # Other
    "building_usage": "Building Usage Code",
    "condominium_tinglyst_area": "Registered Area (m\u00b2)",
    "unit_area_total": "Total Unit Area (m\u00b2)",
    # SFE-specific raw display
    "weighted_area": "Weighted Area (m\u00b2)",
    "land_area": "Plot Area / Grundareal (m\u00b2)",
    "area_building_residential": "Residential Area (m\u00b2)",
    "area_utilized_attic": "Utilised Attic Area (m\u00b2)",
    "area_unused_attic": "Unused Attic Area (m\u00b2)",
    "area_basement": "Basement Area (m\u00b2)",
    "area_legal_residential_basement": "Basement \u2014 Approved for Residential (m\u00b2)",
    "heating_medium": "Heating Medium",
    "facilities_toilet": "Toilet Facilities",
    "facilities_shower": "Shower Facilities",
    "additional_building_1_usage": "Aux. Building 1 Usage",
    "additional_building_1_area": "Aux. Building 1 Area (m\u00b2)",
    "additional_building_2_usage": "Aux. Building 2 Usage",
    "additional_building_2_area": "Aux. Building 2 Area (m\u00b2)",
    "additional_building_3_usage": "Aux. Building 3 Usage",
    "additional_building_3_area": "Aux. Building 3 Area (m\u00b2)",
    "additional_building_4_usage": "Aux. Building 4 Usage",
    "additional_building_4_area": "Aux. Building 4 Area (m\u00b2)",
    "additional_building_5_usage": "Aux. Building 5 Usage",
    "additional_building_5_area": "Aux. Building 5 Area (m\u00b2)",
    # Per-usage aggregated auxiliary buildings (variables view) \u2014 BBR codes
    "aux_area_anneks": "Anneks (BBR 185) Area (m\u00b2)",
    "aux_area_helaars_other": "Anden hel\u00e5rsbeboelse (BBR 190) Area (m\u00b2)",
    "aux_area_workshop": "V\u00e6rksted / Workshop (BBR 223) Area (m\u00b2)",
    "aux_area_garage": "Garage (BBR 910) Area (m\u00b2)",
    "aux_area_carport": "Carport (BBR 920) Area (m\u00b2)",
    "aux_area_shed": "Udhus / Shed (BBR 930) Area (m\u00b2)",
    "aux_area_greenhouse": "Drivhus / Greenhouse (BBR 940) Area (m\u00b2)",
    "aux_area_canopy": "Fritliggende overd\u00e6kning / Canopy (BBR 950) Area (m\u00b2)",
    "aux_area_conservatory": "Fritliggende udestue / Conservatory (BBR 960) Area (m\u00b2)",
    "aux_area_agricultural": "Tiloversbleven landbrugsbygning (BBR 970) Area (m\u00b2)",
    "aux_area_dilapidated": "Faldef\u00e6rdig bygning (BBR 990) Area (m\u00b2)",
}


class PropertyExplainer:
    """Loads hybrid model artifacts and explains individual property valuations."""

    def __init__(self, artifact_path: str):
        artifacts = joblib.load(artifact_path)

        # Property-type metadata (backwards-compat for older artifacts)
        self.property_type: str = artifacts.get("property_type", "condominium")
        self.area_denominator_field: str = artifacts.get(
            "area_denominator_field", "unit_area_residential"
        )
        self.area_label: str = (
            "Weighted Area"
            if self.property_type == "sfe"
            else "Residential Area"
        )
        self.k_neighbors: int = int(artifacts.get("k_neighbors", _FALLBACK_K_NEIGHBORS))
        self.query_k: int = int(artifacts.get("query_k", _FALLBACK_QUERY_K))

        self.beta = artifacts["beta"]
        self.intercept = artifacts["intercept"]
        self.feature_names = artifacts["feature_names"]
        self.tree_sold = artifacts["tree_sold"]
        self.X_all = artifacts["X_all"]
        self.y_all = artifacts["y_all"]
        self.coords_rad = artifacts["coords_rad"]
        self.sold_indices = artifacts["sold_indices"]
        self.log_sales_sqm = artifacts["log_sales_sqm"]
        self.bfe_numbers = artifacts["bfe_numbers"]
        self.addresses = artifacts["addresses"]
        self.property_values_2022 = artifacts["property_values_2022"]
        # For SFE artifacts, `unit_areas` carries the weighted_area.
        self.unit_areas = artifacts["unit_areas"]
        self.weights = artifacts["weights"]
        self.categorical_columns = artifacts["categorical_columns"]
        self.categorical_values = artifacts["categorical_values"]
        self.floors = artifacts["floors"]
        self.sides = artifacts["sides"]
        self.raw_property_data = artifacts["raw_property_data"]
        self.metrics = artifacts["metrics"]

        # Build BFE -> row index lookup
        self.bfe_to_idx = {int(bfe): idx for idx, bfe in enumerate(self.bfe_numbers)}

        # Build address -> BFE lookup (lowercase for case-insensitive search)
        self.address_index: list[tuple[str, int]] = []
        for idx, addr in enumerate(self.addresses):
            addr_str = str(addr)
            if addr_str:
                self.address_index.append(
                    (addr_str.lower(), int(self.bfe_numbers[idx]))
                )

    def search(self, query: str, limit: int = 10) -> list[dict]:
        """Search properties by BFE number prefix or address substring.

        Returned items carry `property_type` so the API can merge results
        from multiple explainers without losing the type information.
        """
        results: list[dict] = []
        q = query.strip()
        q_lower = q.lower()

        # BFE prefix search
        if q.isdigit():
            for bfe in self.bfe_to_idx:
                if str(bfe).startswith(q):
                    idx = self.bfe_to_idx[bfe]
                    results.append(
                        {
                            "bfe_number": bfe,
                            "address": str(self.addresses[idx]),
                            "property_type": self.property_type,
                        }
                    )
                    if len(results) >= limit:
                        break
        else:
            # Address substring search
            for addr_lower, bfe in self.address_index:
                if q_lower in addr_lower:
                    idx = self.bfe_to_idx[bfe]
                    results.append(
                        {
                            "bfe_number": bfe,
                            "address": str(self.addresses[idx]),
                            "property_type": self.property_type,
                        }
                    )
                    if len(results) >= limit:
                        break

        return results

    def explain(self, bfe_number: int) -> ExplanationResponse:
        idx = self.bfe_to_idx.get(bfe_number)
        if idx is None:
            raise KeyError(f"BFE number {bfe_number} not found")

        # --- Retrieve property data ---
        official_value = float(self.property_values_2022[idx])
        unit_area = int(self.unit_areas[idx])
        official_sqm = official_value / unit_area
        address = str(self.addresses[idx])

        # --- Find K nearest SOLD properties ---
        # Condominiums apply in-building reranking (multi-unit ties); SFEs are
        # one-per-coordinate so we just take the first K returned by BallTree.
        query_point = self.coords_rad[idx].reshape(1, -1)
        q_k = min(self.query_k, len(self.sold_indices))
        distances, sold_nn_local_raw = self.tree_sold.query(query_point, k=q_k)

        if self.property_type == "condominium":
            sold_nn_local = rerank_neighbors(
                target_full_idx=idx,
                candidate_local=sold_nn_local_raw[0],
                candidate_dists=distances[0],
                sold_indices=self.sold_indices,
                floors=self.floors,
                sides=self.sides,
                k=self.k_neighbors,
            )
        else:
            sold_nn_local = sold_nn_local_raw[0, : self.k_neighbors]
        # Map local sold-tree indices back to full-array indices
        neighbor_idx = self.sold_indices[sold_nn_local]

        # --- Build neighbor list with sales data ---
        def _safe_int(val):
            if val is None or (isinstance(val, float) and np.isnan(val)):
                return None
            return int(val)

        def _safe_float(val):
            if val is None or (isinstance(val, float) and np.isnan(val)):
                return None
            return round(float(val), 2)

        def _safe_str(val):
            if val is None or (isinstance(val, float) and np.isnan(val)):
                return None
            return str(val)

        neighbors = []
        for ni in neighbor_idx:
            row = self.raw_property_data.iloc[ni]
            neighbors.append(
                Neighbor(
                    bfe_number=int(self.bfe_numbers[ni]),
                    address=str(self.addresses[ni]),
                    sales_price=_safe_int(row.get("sales_price")),
                    trade_date=_safe_str(row.get("trade_date")),
                    adjusted_price_2022=_safe_int(row.get("price_2022")),
                    sqm_price_2022=_safe_float(row.get("square_meter_price_2022")),
                )
            )

        # --- Base price: weighted avg of sold neighbours' sales sqm prices ---
        neighbor_sales_log = self.log_sales_sqm[sold_nn_local]
        base_log_price = float(np.average(neighbor_sales_log, weights=self.weights))
        base_price_dkk = float(np.exp(base_log_price))

        # --- Per-feature contributions ---
        neighbor_features = self.X_all[neighbor_idx]
        weighted_neighbor_avg = np.average(
            neighbor_features, axis=0, weights=self.weights
        )
        feature_diff = self.X_all[idx] - weighted_neighbor_avg
        log_contributions = feature_diff * self.beta

        # Predicted log sqm price (full correction formula)
        X_neighbors = self.X_all[neighbor_idx]
        diff_full = self.X_all[idx][None, :] - X_neighbors
        corrections_full = diff_full @ self.beta
        weighted_correction = float(np.average(corrections_full, weights=self.weights))
        predicted_log_sqm = base_log_price + weighted_correction
        predicted_sqm_dkk = float(np.exp(predicted_log_sqm))

        # Convert log contributions to DKK/m2 via Aumann–Shapley allocation:
        # split the exact total correction proportionally to each feature's log share.
        total_correction_dkk = predicted_sqm_dkk - base_price_dkk
        sum_log = float(np.sum(log_contributions))
        # Guard against sum_log ≈ 0 (subject identical to weighted neighbour avg) so we don't /0.
        if abs(sum_log) > 1e-12:
            dkk_contributions = total_correction_dkk * (log_contributions / sum_log)
        else:
            dkk_contributions = np.zeros_like(log_contributions)
        nonlinear_residual = 0.0  # bars now sum exactly; no leftover phantom term

        # --- Collapse features (categoricals + groups) ---
        contributions = self._collapse_contributions(
            idx, dkk_contributions, nonlinear_residual
        )

        # --- Build raw property data dict ---
        property_data = self._get_raw_property_data(idx)

        # --- Compute valuations ---
        reconstructed_value = int(round(predicted_sqm_dkk * unit_area))
        difference_pct = (reconstructed_value - official_value) / official_value * 100

        return ExplanationResponse(
            property_type=self.property_type,
            area_label=self.area_label,
            bfe_number=bfe_number,
            address=address,
            official_valuation_2022=int(official_value),
            reconstructed_valuation=reconstructed_value,
            official_sqm_price=round(official_sqm, 2),
            reconstructed_sqm_price=round(predicted_sqm_dkk, 2),
            difference_pct=round(difference_pct, 2),
            neighbor_base_price_sqm=round(base_price_dkk, 2),
            unit_area_residential=unit_area,
            contributions=contributions,
            neighbors=neighbors,
            property_data=property_data,
        )

    def _collapse_contributions(
        self,
        idx: int,
        dkk_contributions: np.ndarray,
        nonlinear_residual: float,
    ) -> list[FeatureContribution]:
        """Collapse one-hot and grouped features, sort by |effect|."""
        collapsed: dict[str, float] = {}
        feature_values: dict[str, str] = {}

        cat_values_row = self.categorical_values.iloc[idx]

        for i, fname in enumerate(self.feature_names):
            # Check categorical parent (one-hot encoded)
            parent = None
            for cat_col in self.categorical_columns:
                if fname.startswith(cat_col + "_"):
                    parent = cat_col
                    break

            if parent is not None:
                collapsed[parent] = collapsed.get(parent, 0.0) + dkk_contributions[i]
                if parent not in feature_values:
                    raw_val = cat_values_row.get(parent, "")
                    labeled = _label_categorical(parent, raw_val)
                    feature_values[parent] = labeled if labeled is not None else str(raw_val)
            elif fname in FEATURE_GROUPS:
                # Group derived features
                group_name = FEATURE_GROUPS[fname]
                collapsed[group_name] = (
                    collapsed.get(group_name, 0.0) + dkk_contributions[i]
                )
                if group_name not in feature_values:
                    feature_values[group_name] = self._get_group_value(idx, group_name)
            else:
                collapsed[fname] = float(dkk_contributions[i])
                feature_values[fname] = self._get_feature_value(idx, fname)

        # Add nonlinear residual if non-trivial
        if abs(nonlinear_residual) > 0.01:
            collapsed["nonlinear_residual"] = nonlinear_residual
            feature_values["nonlinear_residual"] = ""

        # Build sorted contribution list
        items = sorted(collapsed.items(), key=lambda x: abs(x[1]), reverse=True)

        contributions = []
        for fname, dkk in items:
            display_name = FEATURE_DISPLAY_NAMES.get(fname, fname)
            value = feature_values.get(fname, "")
            contributions.append(
                FeatureContribution(
                    feature=display_name,
                    value=value,
                    contribution_dkk=round(dkk, 2),
                )
            )

        return contributions

    def _get_group_value(self, idx: int, group_name: str) -> str:
        """Get the display value for a feature group."""
        source = FEATURE_GROUP_VALUE_SOURCE.get(group_name)
        if source is None and group_name == "Location":
            # Show lat, lon
            lat_idx = self.feature_names.index("centroid_lat")
            lon_idx = self.feature_names.index("centroid_lon")
            lat = self.X_all[idx, lat_idx]
            lon = self.X_all[idx, lon_idx]
            return f"{lat:.4f}, {lon:.4f}"
        if source:
            # Try the processed feature matrix first; fall back to raw_property_data
            # for features that aren't in feature_names (e.g. construction_year was
            # dropped from the SFE feature set but still exists in raw_property_data).
            if source in self.feature_names:
                return self._get_feature_value(idx, source)
            if source in self.raw_property_data.columns:
                val = self.raw_property_data.iloc[idx][source]
                if val is None or (isinstance(val, float) and np.isnan(val)):
                    return ""
                if isinstance(val, float) and val == int(val):
                    return str(int(val))
                if isinstance(val, float):
                    return f"{val:.2f}"
                return str(val)
        return ""

    def _get_feature_value(self, idx: int, feature_name: str) -> str:
        """Get the human-readable value of a numeric feature for display."""
        try:
            feat_idx = self.feature_names.index(feature_name)
            val = float(self.X_all[idx, feat_idx])
            # Snap near-integer floats (e.g. sub-epsilon residuals from the
            # standardise/restore round-trip) to the nearest integer so the
            # variables view shows "0" instead of "-0.00" for true-zero cols.
            if abs(val - round(val)) < 0.01:
                return str(int(round(val)))
            return f"{val:.2f}"
        except ValueError:
            return ""

    def _get_raw_property_data(self, idx: int) -> dict[str, str]:
        """Build a dict of original property values for the variables view."""
        row = self.raw_property_data.iloc[idx]
        result = {}
        for col in self.raw_property_data.columns:
            display_name = RAW_DISPLAY_NAMES.get(col, col)
            val = row[col]
            # Use Danish + English label for known BBR categorical codes.
            labeled = _label_categorical(col, val)
            if labeled is not None:
                result[display_name] = labeled
                continue
            if val is None or (isinstance(val, float) and np.isnan(val)):
                result[display_name] = ""
            elif isinstance(val, float) and val == int(val):
                result[display_name] = f"{int(val):,}"
            elif isinstance(val, float):
                result[display_name] = f"{val:.2f}"
            else:
                result[display_name] = str(val)
        return result
