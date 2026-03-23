"""Core explanation logic for the hybrid valuation model."""

import numpy as np
import joblib

from .schemas import ExplanationResponse, FeatureContribution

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
    "plan_usage": "Plan Usage Code",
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
    "heating_supplementary": "Supplementary Heating",
    "has_elevator": "Has Elevator",
    "slks_preserved": "Heritage Preserved",
    "slks_conservation_value": "Heritage Conservation Value",
    "slks_preservation_status": "Heritage Preservation Status",
    "facilities_kitchen": "Kitchen Facilities",
    "municipality_code": "Municipality",
    "region_code": "Region",
    "energy_label": "Energy Label",
}


class PropertyExplainer:
    """Loads hybrid model artifacts and explains individual property valuations."""

    def __init__(self, artifact_path: str):
        artifacts = joblib.load(artifact_path)

        self.beta = artifacts["beta"]
        self.intercept = artifacts["intercept"]
        self.feature_names = artifacts["feature_names"]
        self.tree = artifacts["tree"]
        self.X_all = artifacts["X_all"]
        self.y_all = artifacts["y_all"]
        self.coords_rad = artifacts["coords_rad"]
        self.bfe_numbers = artifacts["bfe_numbers"]
        self.property_values_2022 = artifacts["property_values_2022"]
        self.unit_areas = artifacts["unit_areas"]
        self.weights = artifacts["weights"]
        self.categorical_columns = artifacts["categorical_columns"]
        self.categorical_values = artifacts["categorical_values"]
        self.metrics = artifacts["metrics"]

        # Build BFE → row index lookup
        self.bfe_to_idx = {
            int(bfe): idx for idx, bfe in enumerate(self.bfe_numbers)
        }

    def explain(self, bfe_number: int) -> ExplanationResponse:
        idx = self.bfe_to_idx.get(bfe_number)
        if idx is None:
            raise KeyError(f"BFE number {bfe_number} not found")

        # --- Retrieve property data ---
        official_value = float(self.property_values_2022[idx])
        unit_area = int(self.unit_areas[idx])
        official_sqm = official_value / unit_area

        # --- Find 10 nearest neighbours (including self) ---
        query_point = self.coords_rad[idx].reshape(1, -1)
        distances, indices = self.tree.query(query_point, k=len(self.weights))
        neighbor_idx = indices[0]

        # --- Base price: weighted average of neighbour log prices ---
        neighbor_log_prices = self.y_all[neighbor_idx]
        base_log_price = np.average(neighbor_log_prices, weights=self.weights)
        base_price_dkk = float(np.exp(base_log_price))

        # --- Per-feature contributions ---
        # Weighted average of neighbour feature vectors
        neighbor_features = self.X_all[neighbor_idx]  # (K, n_features)
        weighted_neighbor_avg = np.average(
            neighbor_features, axis=0, weights=self.weights
        )

        # Difference: subject - weighted average of neighbours
        feature_diff = self.X_all[idx] - weighted_neighbor_avg  # (n_features,)

        # Log-space contribution per feature
        log_contributions = feature_diff * self.beta  # (n_features,)

        # Predicted log sqm price (same as the hybrid model formula)
        # Using the full correction: weighted avg of per-neighbour corrections
        X_neighbors = self.X_all[neighbor_idx]
        diff_full = self.X_all[idx][None, :] - X_neighbors
        corrections_full = diff_full @ self.beta
        weighted_correction = float(
            np.average(corrections_full, weights=self.weights)
        )
        predicted_log_sqm = base_log_price + weighted_correction
        predicted_sqm_dkk = float(np.exp(predicted_log_sqm))

        # Convert log contributions to DKK/m2 (first-order approximation)
        dkk_contributions = base_price_dkk * log_contributions

        # Nonlinear residual (gap between sum of approximations and actual)
        total_correction_dkk = predicted_sqm_dkk - base_price_dkk
        sum_approx = float(np.sum(dkk_contributions))
        nonlinear_residual = total_correction_dkk - sum_approx

        # --- Collapse one-hot features to parent categories ---
        contributions = self._collapse_contributions(
            idx, dkk_contributions, nonlinear_residual
        )

        # --- Compute valuations ---
        reconstructed_value = int(round(predicted_sqm_dkk * unit_area))
        difference_pct = (
            (reconstructed_value - official_value) / official_value * 100
        )

        return ExplanationResponse(
            bfe_number=bfe_number,
            official_valuation_2022=int(official_value),
            reconstructed_valuation=reconstructed_value,
            official_sqm_price=round(official_sqm, 2),
            reconstructed_sqm_price=round(predicted_sqm_dkk, 2),
            difference_pct=round(difference_pct, 2),
            neighbor_base_price_sqm=round(base_price_dkk, 2),
            unit_area_residential=unit_area,
            contributions=contributions,
        )

    def _collapse_contributions(
        self,
        idx: int,
        dkk_contributions: np.ndarray,
        nonlinear_residual: float,
    ) -> list[FeatureContribution]:
        """Collapse one-hot features into parent categories and sort by |effect|."""
        collapsed: dict[str, float] = {}
        feature_values: dict[str, str] = {}

        cat_values_row = self.categorical_values.iloc[idx]

        for i, fname in enumerate(self.feature_names):
            parent = None
            for cat_col in self.categorical_columns:
                if fname.startswith(cat_col + "_"):
                    parent = cat_col
                    break

            if parent is not None:
                collapsed[parent] = collapsed.get(parent, 0.0) + dkk_contributions[i]
                if parent not in feature_values:
                    feature_values[parent] = str(cat_values_row.get(parent, ""))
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

    def _get_feature_value(self, idx: int, feature_name: str) -> str:
        """Get the human-readable value of a numeric feature for display."""
        # Find the feature index in the feature matrix
        try:
            feat_idx = self.feature_names.index(feature_name)
            val = self.X_all[idx, feat_idx]
            if val == int(val):
                return str(int(val))
            return f"{val:.2f}"
        except ValueError:
            return ""
