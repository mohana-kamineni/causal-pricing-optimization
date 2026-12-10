"""Basic, Coupled, and Interval-Robust MILP discount optimisation and verification."""

from causal_pricing.optimisation.calibration import (
    CalibratedConstraints,
    calibrate_business_constraints,
)
from causal_pricing.optimisation.coefficients import (
    DiscountCoefficientGrid,
    compute_discount_coefficient_grid,
)
from causal_pricing.optimisation.contracts import (
    OptimisationInputError,
    PolicyElasticityVectors,
    extract_policy_elasticities,
    validate_optimisation_inputs,
)
from causal_pricing.optimisation.milp_builder import (
    BuiltMILP,
    build_basic_milp,
    build_coupled_milp,
    build_milp,
    build_milp_from_components,
)
from causal_pricing.optimisation.scalability import (
    ScalabilityInstancePackage,
    build_scalable_catalog_and_markets,
    build_scalability_instance,
    derive_scalability_instance_seed,
)
from causal_pricing.optimisation.solver import (
    SolveMILPResult,
    decode_solution_vector,
    solve_milp,
)
from causal_pricing.optimisation.verifier import (
    IndependentVerificationReport,
    verify_decoded_allocation,
)

__all__ = [
    "BuiltMILP",
    "CalibratedConstraints",
    "DiscountCoefficientGrid",
    "IndependentVerificationReport",
    "OptimisationInputError",
    "PolicyElasticityVectors",
    "ScalabilityInstancePackage",
    "SolveMILPResult",
    "build_basic_milp",
    "build_coupled_milp",
    "build_milp",
    "build_milp_from_components",
    "build_scalable_catalog_and_markets",
    "build_scalability_instance",
    "calibrate_business_constraints",
    "compute_discount_coefficient_grid",
    "decode_solution_vector",
    "derive_scalability_instance_seed",
    "extract_policy_elasticities",
    "solve_milp",
    "validate_optimisation_inputs",
    "verify_decoded_allocation",
]
