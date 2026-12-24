from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class AgeGrid:
    start: float
    stop: float
    step: float

    def __post_init__(self) -> None:
        if not all(np.isfinite([self.start, self.stop, self.step])):
            raise ValueError("age grid values must be finite")
        if self.start < 0:
            raise ValueError("age grid start cannot be negative")
        if self.step <= 0 or self.stop <= self.start:
            raise ValueError("age grid requires stop > start and step > 0")
        cells = (self.stop - self.start) / self.step
        if abs(cells - round(cells)) > 1e-10:
            raise ValueError("age range must be an integer number of cells")

    @property
    def n_cells(self) -> int:
        return int(round((self.stop - self.start) / self.step))

    @property
    def cell_centers(self) -> FloatArray:
        return (self.start + (np.arange(self.n_cells, dtype=float) + 0.5) * self.step).astype(float)

    @property
    def nodes(self) -> FloatArray:
        return np.linspace(self.start, self.stop, self.n_cells + 1, dtype=float)


@dataclass(frozen=True, slots=True)
class MassBalanceReport:
    initial_mass: float
    final_mass: float
    births: float
    deaths: float
    outflow: float
    residual: float

    def model_dump_jsonable(self) -> dict[str, float]:
        return {
            "initial_mass": self.initial_mass,
            "final_mass": self.final_mass,
            "births": self.births,
            "deaths": self.deaths,
            "outflow": self.outflow,
            "residual": self.residual,
        }


@dataclass(frozen=True, slots=True)
class FemResult:
    """One solved FEM step; pass ``density`` and ``nodes`` to the next step together."""

    density: FloatArray
    nodes: FloatArray
    mass_report: MassBalanceReport
    method: str
    stabilization: str
    assembly: dict[str, float]

    def model_dump_jsonable(self) -> dict[str, object]:
        return {
            "density": self.density.tolist(),
            "nodes": self.nodes.tolist(),
            "mass_report": self.mass_report.model_dump_jsonable(),
            "method": self.method,
            "stabilization": self.stabilization,
            "assembly": self.assembly,
        }


def _as_density(density: NDArray[np.floating[Any]] | list[float], grid: AgeGrid) -> FloatArray:
    arr = np.asarray(density, dtype=float)
    if arr.shape != (grid.n_cells,):
        raise ValueError(f"density shape must be ({grid.n_cells},)")
    if not np.all(np.isfinite(arr)) or np.any(arr < 0):
        raise ValueError("density must be finite and non-negative")
    return arr.astype(float, copy=True)


def _mortality_array(mortality: float | NDArray[np.floating[Any]], n: int) -> FloatArray:
    mu = np.asarray(mortality, dtype=float)
    if mu.shape == ():
        mu = np.full(n, float(mu), dtype=float)
    if mu.shape != (n,) or not np.all(np.isfinite(mu)) or np.any(mu < 0):
        raise ValueError("mortality must be finite, non-negative scalar or cell array")
    return mu.astype(float, copy=False)


def _entry_survival(mortality: float, dt: float) -> float:
    """Mean survival to the end of the step of people entering uniformly during it."""
    exposure = mortality * dt
    return float(-np.expm1(-exposure) / exposure) if exposure > 0.0 else 1.0


def finite_volume_step(
    density: NDArray[np.floating[Any]] | list[float],
    grid: AgeGrid,
    dt: float,
    mortality: float | NDArray[np.floating[Any]],
    inflow: float = 0.0,
) -> tuple[FloatArray, MassBalanceReport]:
    """Conservative upwind age-transport step with exact mortality splitting.

    ``density`` is a per-age density over cells. Reported masses are physical people
    counts, i.e. cell-density sums multiplied by ``grid.step``. Mortality is applied
    by exponential survival ``exp(-mu * dt)`` rather than by clipping an explicit Euler
    hazard step. Entrants arrive uniformly over the step and are exposed to the first
    cell's hazard from entry.
    """
    arr = _as_density(density, grid)
    if not np.isfinite(dt) or dt <= 0 or dt > grid.step:
        raise ValueError("dt must be finite and in (0, grid.step]")
    if not np.isfinite(inflow) or inflow < 0:
        raise ValueError("inflow must be finite and non-negative")
    cfl = dt / grid.step
    mu = _mortality_array(mortality, grid.n_cells)
    survived = arr * np.exp(-mu * dt)
    entrants = inflow * _entry_survival(float(mu[0]), dt)
    deaths = float(np.sum((arr - survived) * grid.step) + dt * (inflow - entrants))
    nxt = np.empty_like(arr)
    nxt[0] = (1.0 - cfl) * survived[0] + cfl * entrants
    if grid.n_cells > 1:
        nxt[1:] = (1.0 - cfl) * survived[1:] + cfl * survived[:-1]
    outflow = float(dt * survived[-1])
    births = float(dt * inflow)
    initial = float(np.sum(arr) * grid.step)
    final = float(np.sum(nxt) * grid.step)
    residual = final - initial - births + deaths + outflow
    return nxt, MassBalanceReport(initial, final, births, deaths, outflow, float(residual))


def constant_hazard_characteristics(
    density: NDArray[np.floating[Any]] | list[float],
    dt: float,
    da: float,
    mortality: float,
    inflow: float = 0.0,
) -> FloatArray:
    """Exact constant-hazard characteristics oracle for the exact cell-shift gate."""
    arr = np.asarray(density, dtype=float)
    if arr.ndim != 1 or not np.all(np.isfinite(arr)) or np.any(arr < 0):
        raise ValueError("density must be finite non-negative vector")
    if (
        not all(np.isfinite([dt, da, mortality, inflow]))
        or dt <= 0
        or da <= 0
        or mortality < 0
        or inflow < 0
    ):
        raise ValueError("dt, da, mortality, and inflow must be valid finite values")
    cfl = dt / da
    if abs(cfl - 1.0) > 1e-12:
        raise ValueError("characteristics oracle currently supports exact cell shift dt == da")
    out = np.empty_like(arr, dtype=float)
    out[0] = inflow * _entry_survival(mortality, dt)
    if arr.size > 1:
        out[1:] = arr[:-1] * np.exp(-mortality * dt)
    return out


def _cell_averages_from_nodes(nodes_values: FloatArray) -> FloatArray:
    return (0.5 * (nodes_values[:-1] + nodes_values[1:])).astype(float)


def _neighbour_average_nodes(cell_values: FloatArray) -> FloatArray:
    interior = _cell_averages_from_nodes(cell_values)
    return np.concatenate((cell_values[:1], interior, cell_values[-1:]))


def _nodes_from_cell_averages(cell_values: FloatArray) -> FloatArray:
    """Local P1 start values with the same total mass as ``cell_values``.

    Neighbouring cells are averaged and the remaining cell error is averaged in once
    more. A cell therefore only affects nodes at most two cells away. The cell averages
    themselves are smoothed by O(h^4), or spread over two cells each side of a jump.
    """
    nodes = _neighbour_average_nodes(cell_values)
    return nodes + _neighbour_average_nodes(cell_values - _cell_averages_from_nodes(nodes))


def _carried_nodes(
    nodes: NDArray[np.floating[Any]] | list[float],
    density: NDArray[np.floating[Any]] | list[float],
    grid: AgeGrid,
) -> FloatArray:
    """Validate a solved nodal vector; undershoots are part of the solution, so allowed."""
    values = np.asarray(nodes, dtype=float)
    if values.shape != (grid.n_cells + 1,) or not np.all(np.isfinite(values)):
        raise ValueError(f"nodes must be finite with shape ({grid.n_cells + 1},)")
    cells = np.asarray(density, dtype=float)
    scale = float(np.max(np.abs(values)))
    if cells.shape != (grid.n_cells,) or not np.allclose(
        cells, _cell_averages_from_nodes(values), rtol=0.0, atol=1e-9 * scale
    ):
        raise ValueError("density must hold the cell averages of nodes")
    return values


def _fem_mass_report(
    initial_density: FloatArray,
    final_density: FloatArray,
    final_nodes: FloatArray,
    grid: AgeGrid,
    dt: float,
    mortality: float,
    inflow: float,
) -> MassBalanceReport:
    initial = float(np.sum(initial_density) * grid.step)
    final = float(np.sum(final_density) * grid.step)
    births = float(dt * inflow)
    deaths = float(dt * mortality * np.sum(final_density) * grid.step)
    outflow = float(dt * final_nodes[-1])
    residual = final - initial - births + deaths + outflow
    return MassBalanceReport(initial, final, births, deaths, outflow, float(residual))


def fem_transport_step(
    density: NDArray[np.floating[Any]] | list[float],
    grid: AgeGrid,
    dt: float,
    mortality: float,
    inflow: float = 0.0,
    nodes: NDArray[np.floating[Any]] | list[float] | None = None,
) -> FemResult:
    """Solve one P1 SUPG implicit FEM step for age transport.

    The solved weak form is backward Euler for ``n_t + n_a + mu n = 0`` with a weakly
    imposed inflow ``b`` at age ``a0 = grid.start`` and natural outflow at ``grid.stop``:

    ``(u, v + tau v_a) + dt (u_a + mu u, v + tau v_a) + dt u(a0) v(a0)
    = (u_old, v + tau v_a) + dt b v(a0)``.

    Testing with ``v = 1`` gives the reported mass balance, so its residual is round-off.
    The implementation assembles the P1 matrices with scikit-fem and solves the
    linear system with SciPy. It returns the solved cell averages directly;
    no characteristic oracle substitution and no positivity clipping are applied.

    Without ``nodes`` the step starts from non-negative cell averages, which smooths the
    profile a little. To chain steps, pass ``density`` and ``nodes`` of the previous
    result: the solution then continues unsmoothed, small undershoots included.
    """
    old_nodes = (
        _nodes_from_cell_averages(_as_density(density, grid))
        if nodes is None
        else _carried_nodes(nodes, density, grid)
    )
    if not all(np.isfinite([dt, mortality, inflow])) or dt <= 0 or dt > grid.step:
        raise ValueError("FEM step requires finite dt in (0, grid.step]")
    if mortality < 0 or inflow < 0:
        raise ValueError("mortality and inflow must be non-negative")
    try:
        from skfem import (  # type: ignore[import-untyped]
            Basis,
            BilinearForm,
            ElementLineP1,
            FacetBasis,
            MeshLine,
            asm,
            solve,
        )
        from skfem.helpers import grad  # type: ignore[import-untyped]
    except Exception as exc:  # pragma: no cover - dependency declared in base package
        raise RuntimeError("scikit-fem and SciPy are required for fem_transport_step") from exc

    mesh = MeshLine(grid.nodes)
    basis = Basis(mesh, ElementLineP1())
    tau = grid.step / 2.0

    @BilinearForm  # type: ignore[untyped-decorator]
    def mass(u: Any, v: Any, _w: Any) -> Any:
        return u * v

    @BilinearForm  # type: ignore[untyped-decorator]
    def test_streamline(u: Any, v: Any, _w: Any) -> Any:
        return u * grad(v)[0]

    @BilinearForm  # type: ignore[untyped-decorator]
    def advection(u: Any, v: Any, _w: Any) -> Any:
        return grad(u)[0] * v

    @BilinearForm  # type: ignore[untyped-decorator]
    def streamline_diffusion(u: Any, v: Any, _w: Any) -> Any:
        return grad(u)[0] * grad(v)[0]

    mtx = asm(mass, basis)
    btx = asm(test_streamline, basis)
    ctx = asm(advection, basis)
    ktx = asm(streamline_diffusion, basis)
    inflow_facet = mesh.facets_satisfying(lambda x: x[0] == grid.start, boundaries_only=True)
    inflow_mtx = asm(mass, FacetBasis(mesh, ElementLineP1(), facets=inflow_facet))
    rhs_operator = mtx + tau * btx
    lhs = rhs_operator + dt * (ctx + tau * ktx + mortality * rhs_operator + inflow_mtx)
    rhs = rhs_operator @ old_nodes + dt * inflow * (inflow_mtx @ np.ones_like(old_nodes))
    solved_nodes = np.asarray(solve(lhs, rhs), dtype=float)
    solved_cells = _cell_averages_from_nodes(solved_nodes)
    report = _fem_mass_report(
        _cell_averages_from_nodes(old_nodes),
        solved_cells,
        solved_nodes,
        grid,
        dt,
        mortality,
        inflow,
    )
    return FemResult(
        density=solved_cells,
        nodes=solved_nodes,
        mass_report=report,
        method="scikit-fem P1 SUPG implicit transport solve",
        stabilization="SUPG tau=h/2 numerical stabilization; solved density returned with no clipping",
        assembly={
            "mass_nnz": float(mtx.nnz),
            "supg_lhs_nnz": float(lhs.nnz),
            "tau": float(tau),
            "solution_min": float(np.min(solved_cells)),
            "solution_max": float(np.max(solved_cells)),
        },
    )
