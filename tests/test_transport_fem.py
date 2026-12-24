from __future__ import annotations

import numpy as np
import pytest

from afp_operations.transport import (
    AgeGrid,
    constant_hazard_characteristics,
    fem_transport_step,
    finite_volume_step,
)


def test_finite_volume_mass_balance_and_boundary_outflow() -> None:
    grid = AgeGrid(0.0, 5.0, 1.0)
    density = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    next_density, report = finite_volume_step(density, grid, dt=1.0, mortality=0.1, inflow=7.0)
    survival = np.exp(-0.1)
    entrants = 7.0 * (1.0 - survival) / 0.1
    assert np.all(next_density >= 0.0)
    assert np.allclose(
        next_density, [entrants, 10.0 * survival, 20.0 * survival, 30.0 * survival, 40.0 * survival]
    )
    assert report.outflow == pytest.approx(50.0 * survival)
    assert report.births == 7.0
    assert report.deaths == pytest.approx(np.sum(density * (1.0 - survival)) + 7.0 - entrants)
    assert report.residual == pytest.approx(0.0)
    with pytest.raises(ValueError):
        finite_volume_step(np.array([1.0, np.inf]), AgeGrid(0, 2, 1), dt=1.0, mortality=0.0)
    with pytest.raises(ValueError):
        AgeGrid(0, 1, 0)


def test_constant_hazard_characteristics_oracle() -> None:
    density = np.array([10.0, 20.0, 30.0, 40.0])
    oracle = constant_hazard_characteristics(density, dt=1.0, da=1.0, mortality=0.2, inflow=5.0)
    entrants = 5.0 * (1.0 - np.exp(-0.2)) / 0.2
    assert np.allclose(
        oracle, [entrants, 10.0 * np.exp(-0.2), 20.0 * np.exp(-0.2), 30.0 * np.exp(-0.2)]
    )
    with pytest.raises(ValueError):
        constant_hazard_characteristics(density, dt=-1.0, da=1.0, mortality=0.0)


def test_fem_adapter_matches_constant_hazard_characteristics_oracle() -> None:
    grid = AgeGrid(0.0, 8.0, 1.0)
    density = np.linspace(1.0, 8.0, grid.n_cells)
    fem = fem_transport_step(density, grid, dt=1.0, mortality=0.05, inflow=3.0)
    oracle = constant_hazard_characteristics(density, dt=1.0, da=1.0, mortality=0.05, inflow=3.0)
    assert fem.method == "scikit-fem P1 SUPG implicit transport solve"
    assert "no clipping" in fem.stabilization
    assert np.all(np.isfinite(fem.density))
    assert np.linalg.norm(fem.density - oracle, ord=np.inf) < 1.0
    assert abs(fem.mass_report.residual) < 1e-12


def test_convergence_to_characteristics_under_refinement() -> None:
    errors: list[float] = []
    for da in (1.0, 0.5):
        grid = AgeGrid(0.0, 10.0, da)
        ages = grid.cell_centers
        density = 1.0 + ages / 10.0
        fv, _ = finite_volume_step(density, grid, dt=da, mortality=0.03, inflow=1.25)
        oracle = constant_hazard_characteristics(density, dt=da, da=da, mortality=0.03, inflow=1.25)
        errors.append(float(np.linalg.norm(fv - oracle, ord=np.inf)))
    assert errors[1] <= errors[0] + 1e-12


def test_finite_volume_non_unit_age_cells_physical_mass_and_exponential_survival() -> None:
    grid = AgeGrid(0.0, 2.0, 0.5)
    density = np.array([4.0, 6.0, 8.0, 10.0])
    next_density, report = finite_volume_step(density, grid, dt=0.25, mortality=3.0, inflow=2.0)
    survived = density * np.exp(-3.0 * 0.25)
    entrants = 2.0 * (1.0 - np.exp(-0.75)) / 0.75
    expected = np.array(
        [
            0.5 * survived[0] + 0.5 * entrants,
            0.5 * survived[1] + 0.5 * survived[0],
            0.5 * survived[2] + 0.5 * survived[1],
            0.5 * survived[3] + 0.5 * survived[2],
        ]
    )
    assert np.allclose(next_density, expected)
    assert report.initial_mass == pytest.approx(np.sum(density) * grid.step)
    assert report.final_mass == pytest.approx(np.sum(next_density) * grid.step)
    assert report.births == pytest.approx(0.25 * 2.0)
    assert report.deaths == pytest.approx(
        np.sum((density - survived) * grid.step) + 0.25 * (2.0 - entrants)
    )
    assert report.outflow == pytest.approx(0.25 * survived[-1])
    assert report.residual == pytest.approx(0.0)


def test_fem_supg_solve_converges_to_smooth_manufactured_transport_solution() -> None:
    mortality = 0.07
    final_errors: list[float] = []
    for step in (0.1, 0.05):
        grid = AgeGrid(0.0, 1.0, step)
        old_density = 1.0 + 0.2 * np.sin(2.0 * np.pi * grid.cell_centers)
        inflow = float(1.0 + 0.2 * np.sin(-2.0 * np.pi * step))
        fem = fem_transport_step(old_density, grid, dt=step, mortality=mortality, inflow=inflow)
        exact = (1.0 + 0.2 * np.sin(2.0 * np.pi * (grid.cell_centers - step))) * np.exp(
            -mortality * step
        )
        final_errors.append(float(np.sqrt(np.mean((fem.density - exact) ** 2))))
        assert fem.assembly["solution_min"] > 0.0
    assert final_errors[1] < 0.65 * final_errors[0]


def test_fem_preserves_constant_steady_profile_and_physical_mass() -> None:
    grid = AgeGrid(2.0, 4.0, 0.1)
    density = np.full(grid.n_cells, 3.0)
    for _ in range(10):
        result = fem_transport_step(density, grid, dt=0.1, mortality=0.0, inflow=3.0)
        density = result.density
        assert result.mass_report.final_mass == pytest.approx(6.0)
        assert result.mass_report.residual == pytest.approx(0.0, abs=2e-13)
    np.testing.assert_allclose(density, 3.0, atol=2e-13)


def test_fem_converges_over_fixed_time_with_time_dependent_inflow() -> None:
    errors = []
    residuals = []
    for elements in (40, 80, 160):
        grid = AgeGrid(0.0, 10.0, 10.0 / elements)
        ages = grid.cell_centers
        density = 1.0 + 0.2 * np.sin(2.0 * np.pi * ages / 10.0)
        dt = 1.0 / elements
        nodes = None
        max_residual = 0.0
        for step in range(elements):
            time = (step + 1) * dt
            inflow = (1.0 + 0.2 * np.sin(-2.0 * np.pi * time / 10.0)) * np.exp(-0.1 * time)
            result = fem_transport_step(
                density, grid, dt, mortality=0.1, inflow=float(inflow), nodes=nodes
            )
            density, nodes = result.density, result.nodes
            max_residual = max(max_residual, abs(result.mass_report.residual))
        exact = (1.0 + 0.2 * np.sin(2.0 * np.pi * (ages - 1.0) / 10.0)) * np.exp(-0.1)
        errors.append(float(np.sqrt(np.mean((density - exact) ** 2))))
        residuals.append(max_residual)
    assert errors[1] < 0.65 * errors[0]
    assert errors[2] < 0.65 * errors[1]
    assert max(residuals) < 1e-12


@pytest.mark.parametrize("mortality", [0.0, 0.05, 1.0])
def test_entrants_are_exposed_to_mortality_from_entry(mortality: float) -> None:
    grid = AgeGrid(0.0, 3.0, 1.0)
    # Independent value: midpoint quadrature of the steady profile 100 exp(-mu a) on [0, 1].
    ages = (np.arange(100_000) + 0.5) / 100_000
    survivors = float(np.mean(100.0 * np.exp(-mortality * ages)))
    oracle = constant_hazard_characteristics(np.zeros(3), 1.0, 1.0, mortality, inflow=100.0)
    fv, report = finite_volume_step(np.zeros(3), grid, 1.0, mortality, inflow=100.0)
    assert oracle[0] == pytest.approx(survivors, rel=1e-9)
    assert fv[0] == pytest.approx(survivors, rel=1e-9)
    assert report.births == 100.0
    assert report.deaths == pytest.approx(100.0 - survivors, abs=1e-6)
    assert report.residual == pytest.approx(0.0, abs=1e-12)


def test_fem_error_does_not_grow_when_only_the_time_step_is_refined() -> None:
    grid = AgeGrid(0.0, 10.0, 0.5)

    def exact(ages: np.ndarray, time: float) -> np.ndarray:
        return 1.0 + 0.5 * np.sin(2.0 * np.pi * (ages - time) / 4.0)

    errors = []
    for steps in (2, 8, 32, 128):
        density, nodes = exact(grid.cell_centers, 0.0), None
        for step in range(1, steps + 1):
            inflow = float(exact(np.array(0.0), step / steps))
            result = fem_transport_step(density, grid, 1.0 / steps, 0.0, inflow, nodes)
            density, nodes = result.density, result.nodes
        errors.append(float(np.max(np.abs(density - exact(grid.cell_centers, 1.0)))))
    assert errors == sorted(errors, reverse=True)
    assert errors[-1] < 0.05  # a tenth of the wave amplitude


def test_fem_single_cell_grid_uses_the_cell_value_at_both_nodes() -> None:
    result = fem_transport_step([3.0], AgeGrid(0.0, 1.0, 1.0), 0.5, 0.0, inflow=3.0)
    np.testing.assert_allclose(result.density, [3.0])


COHORT_GRID = AgeGrid(0.0, 100.0, 1.0)


def _single_cohort(age: float) -> np.ndarray:
    return np.where(COHORT_GRID.cell_centers == age, 100.0, 0.0)


@pytest.mark.parametrize("age", [0.5, 40.5, 99.5])
def test_fem_step_keeps_a_single_cohort_local_and_conserves_its_mass(age: float) -> None:
    result = fem_transport_step(_single_cohort(age), COHORT_GRID, 1.0, 0.02)
    report = result.mass_report
    assert report.initial_mass == pytest.approx(100.0, rel=1e-14)
    assert report.residual == pytest.approx(0.0, abs=1e-12)
    # Independent value: transport at unit speed moves the cohort one year.
    far = np.abs(COHORT_GRID.cell_centers - age) > 20.0
    assert np.max(np.abs(result.density[far])) < 1e-3
    if age < 99.0:
        assert report.final_mass == pytest.approx(100.0 * np.exp(-0.02), rel=5e-4)
        assert report.outflow == pytest.approx(0.0, abs=1e-6)


def test_fem_step_confines_a_jump_in_a_steady_profile() -> None:
    ages = COHORT_GRID.cell_centers
    steady = 100.0 * np.exp(-0.02 * ages)
    jump = np.where(ages == 40.5, 1.3, 1.0)
    result = fem_transport_step(steady * jump, COHORT_GRID, 1.0, 0.02, inflow=100.0)
    far = np.abs(ages - 40.5) > 15.0
    assert np.max(np.abs(result.density - steady)[far]) < 0.1
    assert result.mass_report.outflow == pytest.approx(100.0 * np.exp(-2.0), rel=0.01)
    assert result.mass_report.residual == pytest.approx(0.0, abs=1e-11)


@pytest.mark.parametrize("steps_per_year", [1, 4, 12])
def test_chained_fem_steps_carry_undershoots_and_follow_a_cohort(steps_per_year: int) -> None:
    density, nodes = _single_cohort(40.5), None
    lowest = 0.0
    for _ in range(5 * steps_per_year):
        result = fem_transport_step(density, COHORT_GRID, 1.0 / steps_per_year, 0.02, 0.0, nodes)
        density, nodes = result.density, result.nodes
        lowest = min(lowest, float(nodes.min()))
        assert result.mass_report.residual == pytest.approx(0.0, abs=1e-12)
    assert -12.5 <= lowest < 0.0  # the undershoot documented in THEORY.md
    # Independent value: five years of ageing at constant hazard.
    assert result.mass_report.final_mass == pytest.approx(100.0 * np.exp(-0.1), rel=2e-3)
    mean_age = float(density @ COHORT_GRID.cell_centers / density.sum())
    assert mean_age == pytest.approx(45.5, abs=0.1)


@pytest.mark.parametrize("seed", range(5))
def test_chained_fem_steps_finish_on_poisson_counts(seed: int) -> None:
    survival = np.exp(-np.exp((COHORT_GRID.cell_centers - 85.0) / 9.0))
    density = np.random.default_rng(seed).poisson(1000.0 * survival).astype(float)
    nodes = None
    for _ in range(20):
        result = fem_transport_step(density, COHORT_GRID, 0.25, 0.02, 1000.0, nodes)
        density, nodes = result.density, result.nodes
        assert result.mass_report.residual == pytest.approx(0.0, abs=1e-9)


def test_fem_carried_nodes_must_match_the_density() -> None:
    first = fem_transport_step(_single_cohort(40.5), COHORT_GRID, 0.25, 0.0)
    assert first.density.min() < 0.0
    with pytest.raises(ValueError, match="non-negative"):
        fem_transport_step(first.density, COHORT_GRID, 0.25, 0.0)
    with pytest.raises(ValueError, match="cell averages of nodes"):
        fem_transport_step(_single_cohort(40.5), COHORT_GRID, 0.25, 0.0, nodes=first.nodes)
    with pytest.raises(ValueError, match="finite with shape"):
        fem_transport_step(first.density, COHORT_GRID, 0.25, 0.0, nodes=first.density)
