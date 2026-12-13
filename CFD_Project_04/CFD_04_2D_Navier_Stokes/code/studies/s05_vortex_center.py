
import json
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from scipy.interpolate import RegularGridInterpolator
from scipy.sparse import diags, eye, kron
from scipy.sparse.linalg import spsolve
from scipy.ndimage import maximum_filter, minimum_filter, label


P, U, V = 0, 1, 2

SOLUTION_FILE = Path("results/s04_tall_cavity/solution.npz")
RESULTS_DIR = Path("results/s05_vorticity_analysis")


# =========================================================
# Load saved solution
# =========================================================

def load_solution():

    if not SOLUTION_FILE.exists():
        raise FileNotFoundError(
            f"Solution file not found: {SOLUTION_FILE}"
        )

    with np.load(SOLUTION_FILE) as data:

        state = data["state"]
        x = data["x"][1:-1]
        y = data["y"][1:-1]

        config = json.loads(data["config"].item())

    return state, x, y, config


# =========================================================
# Calculate vorticity (internal calculation)
# =========================================================

def calculate_vorticity(state, x, y):

    u = state[1:-1, 1:-1, U]
    v = state[1:-1, 1:-1, V]

    dv_dx = np.gradient(
        v, x,
        axis=0,
        edge_order=2
    )

    du_dy = np.gradient(
        u, y,
        axis=1,
        edge_order=2
    )

    omega = dv_dx - du_dy

    return omega


# =========================================================
# Calculate streamfunction
# =========================================================

def calculate_streamfunction(omega, x, y, config):

    nx, ny = omega.shape

    dx = x[1] - x[0]
    dy = y[1] - y[0]

    # Physical wall coordinates
    x_nodes = np.linspace(
        0, config["width"], nx + 1
    )

    y_nodes = np.linspace(
        0, config["height"], ny + 1
    )

    # -----------------------------------------------------
    # Interpolate cell-centred vorticity onto interior nodes
    # -----------------------------------------------------

    interpolator = RegularGridInterpolator(
        (x, y),
        omega,
        method="linear"
    )

    X_inner, Y_inner = np.meshgrid(
        x_nodes[1:-1],
        y_nodes[1:-1]
    )

    points = np.column_stack((
        X_inner.ravel(),
        Y_inner.ravel()
    ))

    omega_nodes = interpolator(points).reshape(
        X_inner.shape
    )

    # -----------------------------------------------------
    # Solve -Laplacian(psi) = omega
    # -----------------------------------------------------

    nxi = nx - 1
    nyi = ny - 1

    # Second-derivative matrices
    Tx = diags(
        [
            -np.ones(nxi - 1) / dx**2,
            2 * np.ones(nxi) / dx**2,
            -np.ones(nxi - 1) / dx**2
        ],
        [-1, 0, 1],
        format="csr"
    )

    Ty = diags(
        [
            -np.ones(nyi - 1) / dy**2,
            2 * np.ones(nyi) / dy**2,
            -np.ones(nyi - 1) / dy**2
        ],
        [-1, 0, 1],
        format="csr"
    )

    # Two-dimensional Poisson matrix
    A = (
        kron(eye(nyi), Tx, format="csr")
        + kron(Ty, eye(nxi), format="csr")
    )

    # Solve linear system
    rhs = omega_nodes.ravel()

    psi_inner = spsolve(A, rhs).reshape(
        nyi, nxi
    )

    # Apply zero streamfunction on all walls
    psi = np.zeros((ny + 1, nx + 1))
    psi[1:-1, 1:-1] = psi_inner

    return x_nodes, y_nodes, psi


# =========================================================
# Refine extremum location using quadratic interpolation
# =========================================================

def refine_extremum_quadratic(
    psi,
    x_nodes,
    y_nodes,
    i,
    j,
    kind
):

    # Original grid-node location
    x0 = x_nodes[i]
    y0 = y_nodes[j]
    psi0 = psi[j, i]

    dx = x_nodes[1] - x_nodes[0]
    dy = y_nodes[1] - y_nodes[0]

    # A 3x3 neighborhood is required
    if i < 1 or i >= len(x_nodes) - 1:
        return x0, y0, psi0, False

    if j < 1 or j >= len(y_nodes) - 1:
        return x0, y0, psi0, False

    # Extract local 3x3 streamfunction patch
    patch = psi[j-1:j+2, i-1:i+2]

    # Normalized local coordinates
    offsets = np.array([-1.0, 0.0, 1.0])

    xi, eta = np.meshgrid(
        offsets,
        offsets
    )

    # Quadratic model:
    #
    # psi = a*xi^2 + b*xi*eta + c*eta^2
    #       + d*xi + e*eta + f

    X = np.column_stack((
        xi.ravel()**2,
        (xi * eta).ravel(),
        eta.ravel()**2,
        xi.ravel(),
        eta.ravel(),
        np.ones(9)
    ))

    values = patch.ravel()

    # Least-squares quadratic fit
    coefficients, _, _, _ = np.linalg.lstsq(
        X,
        values,
        rcond=None
    )

    a, b, c, d, e, f = coefficients

    # Hessian matrix
    H = np.array([
        [2*a, b],
        [b, 2*c]
    ])

    eigenvalues = np.linalg.eigvalsh(H)

    # Check correct curvature
    if kind == "Maximum":
        valid_curvature = np.all(eigenvalues < 0)

    else:
        valid_curvature = np.all(eigenvalues > 0)

    if not valid_curvature:
        return x0, y0, psi0, False

    # Reject poorly conditioned Hessians
    if np.linalg.cond(H) > 1e10:
        return x0, y0, psi0, False

    # Find stationary point:
    #
    # H @ [xi_center, eta_center] = -[d, e]

    try:

        xi_center, eta_center = np.linalg.solve(
            H,
            -np.array([d, e])
        )

    except np.linalg.LinAlgError:

        return x0, y0, psi0, False

    # Reject points outside the local neighborhood
    if abs(xi_center) > 1.0 or abs(eta_center) > 1.0:
        return x0, y0, psi0, False

    # Convert normalized coordinates to physical coordinates
    x_refined = x0 + xi_center * dx
    y_refined = y0 + eta_center * dy

    # Evaluate fitted streamfunction at refined location
    psi_refined = (
        a * xi_center**2
        + b * xi_center * eta_center
        + c * eta_center**2
        + d * xi_center
        + e * eta_center
        + f
    )

    return x_refined, y_refined, psi_refined, True


# =========================================================
# Detect vortex centers from streamfunction extrema
# =========================================================

def detect_vortex_centers(
    psi,
    x_nodes,
    y_nodes,
    relative_threshold=1e-3
):

    interior = psi[1:-1, 1:-1]

    scale = np.max(np.abs(interior))

    if scale == 0:
        return []

    threshold = relative_threshold * scale
    atol = max(scale * 1e-12, 1e-15)

    centers = []

    # Find local maxima and minima
    for kind, filter_function in [
        ("Maximum", maximum_filter),
        ("Minimum", minimum_filter)
    ]:

        local_extrema = filter_function(
            interior,
            size=3,
            mode="nearest"
        )

        mask = np.isclose(
            interior,
            local_extrema,
            rtol=1e-10,
            atol=atol
        )

        if kind == "Maximum":
            mask &= interior > threshold

        else:
            mask &= interior < -threshold

        # Group adjacent points belonging to the same extremum
        regions, number = label(mask)

        for region_id in range(1, number + 1):

            locations = np.argwhere(
                regions == region_id
            )

            values = interior[regions == region_id]

            if kind == "Maximum":
                selected = np.argmax(values)

            else:
                selected = np.argmin(values)

            j, i = locations[selected]

            # Convert interior indices to full-grid indices
            i += 1
            j += 1

            # -------------------------------------------------
            # Refine center using quadratic interpolation
            # -------------------------------------------------

            x_center, y_center, psi_center, refined = (
                refine_extremum_quadratic(
                    psi,
                    x_nodes,
                    y_nodes,
                    i,
                    j,
                    kind
                )
            )

            centers.append({
                "type": kind,
                "x": x_center,
                "y": y_center,
                "psi": psi_center,
                "quadratic_refinement": refined
            })

    # Sort by absolute streamfunction value
    centers.sort(
        key=lambda center: abs(center["psi"]),
        reverse=True
    )

    return centers


# =========================================================
# Plot velocity magnitude, streamlines and vortex centers
# =========================================================

def plot_flow_field(
    x,
    y,
    state,
    centers,
    config
):

    # Extract interior velocity components
    u = state[1:-1, 1:-1, U].T
    v = state[1:-1, 1:-1, V].T

    # Velocity magnitude
    velocity = np.sqrt(u**2 + v**2)

    fig, ax = plt.subplots(figsize=(7, 9))

    # -----------------------------------------------------
    # Velocity magnitude contour
    # -----------------------------------------------------

    contour = ax.contourf(
        x,
        y,
        velocity,
        levels=60,
        cmap="viridis"
    )

    fig.colorbar(
        contour,
        ax=ax,
        label="Velocity magnitude"
    )

    # -----------------------------------------------------
    # Streamlines
    # -----------------------------------------------------

    ax.streamplot(
        x,
        y,
        u,
        v,
        color="white",
        density=1.5,
        linewidth=0.8,
        arrowsize=0.9
    )

    # -----------------------------------------------------
    # Mark detected vortex centers
    # -----------------------------------------------------

    for i, center in enumerate(centers, start=1):

        xc = center["x"]
        yc = center["y"]

        ax.scatter(
            xc,
            yc,
            marker="x",
            color="red",
            s=100,
            linewidths=2.5,
            zorder=5
        )

        ax.annotate(
            f"C{i} ({xc:.4f}, {yc:.4f})",
            (xc, yc),
            xytext=(8, 8),
            textcoords="offset points",
            color="white",
            fontsize=9,
            fontweight="bold",
            bbox=dict(
                facecolor="black",
                alpha=0.7,
                edgecolor="none",
                pad=2
            )
        )

    # -----------------------------------------------------
    # Formatting
    # -----------------------------------------------------

    ax.set_xlabel("x")
    ax.set_ylabel("y")

    ax.set_title(
        "Tall Cavity: Velocity Field and Vortex Centers",
        fontsize=14,
        fontweight="bold"
    )

    ax.set_xlim(0, config["width"])
    ax.set_ylim(0, config["height"])
    ax.set_aspect("equal")

    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / "velocity_streamlines_vortex_centers.png",
        dpi=300,
        bbox_inches="tight"
    )
    fig.savefig(
            RESULTS_DIR / "velocity_streamlines_vortex_centers.pdf",
            dpi=300,
            bbox_inches="tight"
        )

    plt.show()


# =========================================================
# Main execution
# =========================================================

def run_vorticity_analysis():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    state, x, y, config = load_solution()

    # Calculate vorticity internally
    omega = calculate_vorticity(
        state, x, y
    )

    # Reconstruct streamfunction
    x_nodes, y_nodes, psi = calculate_streamfunction(
        omega, x, y, config
    )

    # Detect and refine vortex centers
    centers = detect_vortex_centers(
        psi,
        x_nodes,
        y_nodes,
        relative_threshold=1e-3
    )

    # -----------------------------------------------------
    # Print detected centers
    # -----------------------------------------------------

    print("\nDetected vortex centers:")
    print("----------------------------------------")

    if not centers:

        print("No vortex centers detected.")

    else:

        for i, center in enumerate(centers, start=1):

            refinement_status = (
                "Quadratic refinement successful"
                if center["quadratic_refinement"]
                else "Grid-node estimate (refinement unavailable)"
            )

            print(
                f"C{i} ({center['type']}): "
                f"x = {center['x']:.6f}, "
                f"y = {center['y']:.6f}, "
                f"psi = {center['psi']:.6e} | "
                f"{refinement_status}"
            )

    # -----------------------------------------------------
    # Save numerical fields
    # -----------------------------------------------------

    np.savez_compressed(
        RESULTS_DIR / "vorticity_streamfunction.npz",
        omega=omega,
        psi=psi,
        x=x,
        y=y,
        x_nodes=x_nodes,
        y_nodes=y_nodes
    )

    # -----------------------------------------------------
    # Save detected centers
    # -----------------------------------------------------

    with open(
        RESULTS_DIR / "vortex_centers.csv",
        "w",
        newline=""
    ) as file:

        fieldnames = [
            "type",
            "x",
            "y",
            "psi",
            "quadratic_refinement"
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(centers)

    # -----------------------------------------------------
    # Generate combined figure
    # -----------------------------------------------------

    plot_flow_field(
        x,
        y,
        state,
        centers,
        config
    )


if __name__ == "__main__":
    run_vorticity_analysis()
