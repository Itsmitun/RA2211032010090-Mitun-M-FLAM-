"""fits_params.py

Refactored so heavy work runs only when executed as a script. This allows safe import
for tests and CI smoke checks.

Usage:
  - Place `xy_data.csv` in the same folder (if you want to run the full fit)
  - Create and activate a virtualenv, install requirements, then run:
      python fits_params.py

The heavy computation (differential evolution + least squares) is inside main().
"""
from math import radians
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, least_squares
from scipy.interpolate import interp1d


# --------- Model definition ----------
# x = t*cos(theta) - exp(M*|t|)*sin(0.3 t)*sin(theta) + X
# y = 42 + t*sin(theta) + exp(M*|t|)*sin(0.3 t)*cos(theta)
def model_xy(t, p):
    # p = [theta (rad), M, X]
    theta, M, X = p
    expterm = np.exp(M * np.abs(t))
    sinpart = np.sin(0.3 * t)
    x = t * np.cos(theta) - expterm * sinpart * np.sin(theta) + X
    y = 42.0 + t * np.sin(theta) + expterm * sinpart * np.cos(theta)
    return x, y


# Residuals for least squares: stacked x and y residuals
def residuals(p, t_obs, xy_obs):
    x_pred, y_pred = model_xy(t_obs, p)
    res = np.r_[x_pred - xy_obs[:, 0], y_pred - xy_obs[:, 1]]
    return res


def objective_vec(p, t_obs, xy_obs):
    r = residuals(p, t_obs, xy_obs)
    return np.sum(r ** 2)


def main(csv_path="xy_data.csv"):
    # Read data (skip header row if present)
    df = pd.read_csv(csv_path, skiprows=1, header=None)

    # default: only x,y given -> assume uniformly sampled t in (6,60)
    x_obs = df.iloc[:, 0].to_numpy().astype(float)
    y_obs = df.iloc[:, 1].to_numpy().astype(float)
    t_obs = np.linspace(6, 60, len(x_obs))

    # if file has three columns assume t,x,y
    if df.shape[1] >= 3:
        t_obs = df.iloc[:, 0].to_numpy().astype(float)
        x_obs = df.iloc[:, 1].to_numpy().astype(float)
        y_obs = df.iloc[:, 2].to_numpy().astype(float)

    print(f"Loaded {len(t_obs)} points. t range: {t_obs.min():.3f} to {t_obs.max():.3f}")

    xy_obs = np.column_stack([x_obs, y_obs])

    # --------- Bounds and initial ranges ----------
    theta_lo = 0.0
    theta_hi = radians(50.0)  # ~0.87266 rad
    M_lo, M_hi = -0.05, 0.05
    X_lo, X_hi = 0.0, 100.0

    bounds_lower = [theta_lo, M_lo, X_lo]
    bounds_upper = [theta_hi, M_hi, X_hi]

    # --------- Global search (differential evolution) to get good start ----------
    de_bounds = [(bounds_lower[i], bounds_upper[i]) for i in range(3)]
    print("Running global search (differential evolution) — this may take a little while...")
    res_de = differential_evolution(lambda v: objective_vec(v, t_obs, xy_obs), de_bounds,
                                    maxiter=400, popsize=12, tol=1e-6)
    p0 = res_de.x
    print("DE initial guess:", p0)

    # --------- Local refinement (least_squares) ----------
    lsq = least_squares(residuals, p0, args=(t_obs, xy_obs),
                        bounds=(bounds_lower, bounds_upper),
                        method="trf", loss="huber", f_scale=1.0, max_nfev=5000)

    theta_est, M_est, X_est = lsq.x
    print("Estimated parameters (theta radians, M, X):")
    print(f"theta = {theta_est:.8f} rad  = {np.degrees(theta_est):.6f} deg")
    print(f"M     = {M_est:.8e}")
    print(f"X     = {X_est:.8f}")

    # --------- Compute L1 metric on dense uniform t grid (6,60) ----------
    t_eval = np.linspace(6.0, 60.0, 1000)
    x_est_eval, y_est_eval = model_xy(t_eval, [theta_est, M_est, X_est])

    # approximate expected by interpolating observed points
    fx = interp1d(t_obs, x_obs, kind="cubic", bounds_error=False, fill_value="extrapolate")
    fy = interp1d(t_obs, y_obs, kind="cubic", bounds_error=False, fill_value="extrapolate")
    x_true_eval = fx(t_eval)
    y_true_eval = fy(t_eval)

    L1 = np.sum(np.abs(x_est_eval - x_true_eval) + np.abs(y_est_eval - y_true_eval))
    print(f"L1 distance on dense grid (1000 samples): {L1:.6f}")

    # L1 on observed t points (direct)
    x_est_obs, y_est_obs = model_xy(t_obs, [theta_est, M_est, X_est])
    L1_obs = np.sum(np.abs(x_est_obs - x_obs) + np.abs(y_est_obs - y_obs))
    print(f"L1 distance on observed points: {L1_obs:.6f}")

    # --------- Plot for sanity (optional) ----------
    try:
        import matplotlib.pyplot as plt

        plt.figure(figsize=(8, 6))
        plt.scatter(x_obs, y_obs, s=6, alpha=0.6, label="observed points")
        plt.plot(x_est_eval, y_est_eval, "-", lw=1.2, label="fitted curve")
        plt.axis("equal")
        plt.legend()
        plt.title("Observed points and fitted parametric curve")
        plt.savefig("fit_preview.png", dpi=150)
        print("Saved plot to fit_preview.png")
    except Exception as e:
        print("Plotting failed:", e)

    # --------- Produce LaTeX/Desmos submission string ----------
    latex_str = r"\left(t\cos({theta:.6f}) - e^{{{M:.6f}\left|t\right|}}\sin(0.3t)\sin({theta:.6f}) + {X:.6f},\ 42 + t\sin({theta:.6f}) + e^{{{M:.6f}\left|t\right|}}\sin(0.3t)\cos({theta:.6f})\right)".format(
        theta=theta_est, M=M_est, X=X_est
    )
    print("\nLaTeX/Desmos submission string:\n")
    print(latex_str)


if __name__ == "__main__":
    main()
