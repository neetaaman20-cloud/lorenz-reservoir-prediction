"""
Predicting chaos with a reservoir computer (echo state network).

The Lorenz system is the classic "butterfly" of chaos theory: three simple
equations whose solution never repeats and is extremely sensitive to its
starting point. Two nearly identical starts separate exponentially fast,
which is why long-term weather forecasting is impossible in principle.

This script asks: how far ahead can a small neural network predict it anyway?

The network is an Echo State Network (ESN), also called reservoir computing:

    input (x, y, z) --> [ big random reservoir of 500 neurons ] --> output

The clever part is what we do NOT train. The reservoir's internal wiring is
random and fixed forever. The only learned part is a simple linear readout
layer on top, fitted with ridge regression in one closed-form step - no
backpropagation, no epochs, no gradient descent. The reservoir acts like a
pond: each input makes ripples, and the readout learns to read the pattern
of ripples to guess what happens next.

After training on 120 time units of Lorenz data, we cut the network loose:
it feeds its own predictions back in as inputs ("free-running") and we
measure how long it stays close to the true trajectory before chaos wins.

Run:  python lorenz_prediction.py
Output: assets/output.png and assets/output.svg next to this script.
"""

import os
import time

import matplotlib

matplotlib.use("Agg")  # draw to files, no display needed
import matplotlib.pyplot as plt
import numpy as np
from scipy import sparse

# --------------------------------------------------------------------------
# Settings (fixed seed everywhere, so every run gives identical results)
# --------------------------------------------------------------------------
SEED = 42
DT = 0.01               # time step of the simulation
TRANSIENT_STEPS = 2_000   # thrown away: let the system settle onto the attractor
TRAIN_STEPS = 12_000      # 120 time units of training data
TEST_STEPS = 8_000        # ground truth kept aside for checking predictions
PREDICT_STEPS = 1_000     # free-running forecast length: 10 time units
WASHOUT = 500             # reservoir steps ignored while it "warms up"

N_RESERVOIR = 500       # neurons in the reservoir
DENSITY = 0.10          # each neuron connects to ~10% of the others
SPECTRAL_RADIUS = 0.8   # < 1 keeps echoes fading instead of exploding
INPUT_SCALE = 0.5       # strength of the input connections
LEAK_RATE = 0.16        # how fast neurons update (small = longer memory)
RIDGE_BETA = 1e-6       # tiny regularisation for the readout regression
ERROR_LIMIT = 0.5       # prediction counts as "valid" below this error


# --------------------------------------------------------------------------
# 1. Generate Lorenz data with RK4 integration
# --------------------------------------------------------------------------
def lorenz_rhs(state):
    """The three Lorenz equations (sigma=10, rho=28, beta=8/3 = classic chaos)."""
    x, y, z = state
    sigma, rho, beta = 10.0, 28.0, 8.0 / 3.0
    return np.array([
        sigma * (y - x),
        x * (rho - z) - y,
        x * y - beta * z,
    ])


def integrate_lorenz(n_steps, dt=DT):
    """Step the Lorenz system forward with the RK4 method.

    RK4 looks at the slope four times per step and averages them, which is
    far more accurate than plain Euler steps for the same step size.
    """
    trajectory = np.empty((n_steps, 3))
    state = np.array([1.0, 1.0, 1.0])  # arbitrary starting point
    for i in range(n_steps):
        trajectory[i] = state
        k1 = lorenz_rhs(state)
        k2 = lorenz_rhs(state + 0.5 * dt * k1)
        k3 = lorenz_rhs(state + 0.5 * dt * k2)
        k4 = lorenz_rhs(state + dt * k3)
        state = state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    return trajectory


# --------------------------------------------------------------------------
# 2. The echo state network
# --------------------------------------------------------------------------
class EchoStateNetwork:
    """A random reservoir + a trainable linear readout.

    Only the readout (W_out) is ever learned. W_in and W are random and
    fixed - that is the whole idea of reservoir computing.
    """

    def __init__(self, n_reservoir=N_RESERVOIR, seed=SEED):
        rng = np.random.default_rng(seed)
        self.n = n_reservoir

        # Input weights: how strongly (x, y, z) poke each neuron.
        self.W_in = rng.uniform(-INPUT_SCALE, INPUT_SCALE, size=(self.n, 3))

        # Reservoir weights: random, sparse (most entries are zero).
        W = rng.standard_normal((self.n, self.n))
        W[rng.random((self.n, self.n)) > DENSITY] = 0.0

        # Rescale so the largest eigenvalue (spectral radius) is 0.8.
        # Below 1, the influence of old inputs gradually fades - the network
        # remembers the recent past without being haunted by the distant past.
        largest_eigenvalue = np.max(np.abs(np.linalg.eigvals(W)))
        W *= SPECTRAL_RADIUS / largest_eigenvalue

        # Sparse storage: multiplying by a mostly-zero matrix is much faster.
        self.W = sparse.csr_matrix(W)
        self.W_out = None  # filled in by train()

    def step(self, state, u):
        """Advance the reservoir one step given input u = (x, y, z).

        new = (1 - leak) * old + leak * tanh(input drive + recurrent drive)
        The leak makes neurons change slowly, giving the network memory
        over the ~0.1 time-unit scale the Lorenz system moves on.
        """
        drive = self.W_in @ u + self.W @ state
        return (1.0 - LEAK_RATE) * state + LEAK_RATE * np.tanh(drive)

    def run_through(self, inputs, state=None):
        """Feed a whole sequence of true inputs, collecting reservoir states."""
        if state is None:
            state = np.zeros(self.n)
        states = np.empty((len(inputs), self.n))
        for i, u in enumerate(inputs):
            state = self.step(state, u)
            states[i] = state
        return states, state

    def train(self, inputs, targets):
        """Fit ONLY the readout: targets ~= states @ W_out.T (ridge regression).

        Ridge regression = least squares plus a small penalty on large
        weights. It can be written as one bigger least-squares problem
        (stack sqrt(beta)*I under the states, zeros under the targets),
        which numpy.linalg.lstsq then solves directly.
        """
        states, final_state = self.run_through(inputs)

        # Skip the washout: early states still reflect the zero starting
        # state rather than the input, so they would teach the readout junk.
        states = states[WASHOUT:]
        targets = targets[WASHOUT:]

        stacked_states = np.vstack([states, np.sqrt(RIDGE_BETA) * np.eye(self.n)])
        stacked_targets = np.vstack([targets, np.zeros((self.n, 3))])
        solution, *_ = np.linalg.lstsq(stacked_states, stacked_targets, rcond=None)
        self.W_out = solution.T  # shape (3, n_reservoir)
        return final_state

    def free_run(self, state, n_steps):
        """Predict n_steps ahead feeding predictions back as inputs.

        This is the real test: the network never sees the truth again, so
        every small error is fed back in and chaos amplifies it.
        """
        predictions = np.empty((n_steps, 3))
        for i in range(n_steps):
            u_next = self.W_out @ state      # readout guesses the next point
            predictions[i] = u_next
            state = self.step(state, u_next)  # ...and eats its own guess
        return predictions


def valid_prediction_time(predicted, true):
    """How long (in time units) the forecast stays close to the truth.

    Error at each step = RMS distance between predicted and true point,
    in normalised units (each coordinate scaled to std 1, so an error of
    0.5 means "half a standard deviation away" - still clearly tracking).
    """
    error = np.linalg.norm(predicted - true, axis=1) / np.sqrt(3)
    over_limit = np.where(error > ERROR_LIMIT)[0]
    first_bad_step = over_limit[0] if len(over_limit) else len(error)
    return first_bad_step * DT, error


# --------------------------------------------------------------------------
# 3. Put it together
# --------------------------------------------------------------------------
def main():
    start_time = time.time()
    rng_note = f"seed={SEED}"
    print(f"Lorenz prediction with an echo state network ({rng_note})")
    print("-" * 60)

    # --- Data -------------------------------------------------------------
    total_steps = TRANSIENT_STEPS + TRAIN_STEPS + TEST_STEPS
    raw = integrate_lorenz(total_steps)
    raw = raw[TRANSIENT_STEPS:]  # drop the settling-in transient

    train_raw = raw[:TRAIN_STEPS]
    test_raw = raw[TRAIN_STEPS:]

    # Normalise each coordinate to mean 0, std 1 (z lives around 23, x and y
    # around 0 - without this, z would shout over the other two).
    mean, std = train_raw.mean(axis=0), train_raw.std(axis=0)
    train = (train_raw - mean) / std
    test = (test_raw - mean) / std
    print(f"Training data : {TRAIN_STEPS} steps = {TRAIN_STEPS * DT:.0f} time units")
    print(f"Reservoir     : {N_RESERVOIR} neurons, spectral radius {SPECTRAL_RADIUS}, "
          f"leak {LEAK_RATE}")

    # --- Train: inputs are points t, targets are the next point t+1 -------
    esn = EchoStateNetwork()
    final_state = esn.train(inputs=train[:-1], targets=train[1:])
    # One extra step so the reservoir has seen the very last training point;
    # from here on it must predict the unseen test segment by itself.
    final_state = esn.step(final_state, train[-1])
    print("Readout trained with ridge regression (reservoir itself untouched).")

    # --- Free-running forecast --------------------------------------------
    predicted = esn.free_run(final_state, PREDICT_STEPS)
    true = test[:PREDICT_STEPS]
    valid_time, error = valid_prediction_time(predicted, true)
    print(f"\nFree-running forecast from the end of the training data:")
    print(f"  valid prediction time (error < {ERROR_LIMIT}): {valid_time:.2f} time units")
    print(f"  (the Lorenz Lyapunov time is ~1.1 time units, so this is roughly "
          f"{valid_time / 1.1:.1f} Lyapunov times)")

    # --- Honesty check: same test from 5 other starting points ------------
    # One lucky start could flatter the network, so repeat the forecast from
    # several other places in the test data (warming the reservoir up on the
    # 500 true points before each start, as a forecaster would).
    other_valid_times = []
    for offset in (1000, 2000, 3000, 4000, 5000):
        _, warm_state = esn.run_through(test[offset - WASHOUT:offset])
        forecast = esn.free_run(warm_state, PREDICT_STEPS)
        t_valid, _ = valid_prediction_time(forecast, test[offset:offset + PREDICT_STEPS])
        other_valid_times.append(t_valid)
    print(f"  valid times from 5 other starting points: "
          f"{[round(t, 2) for t in other_valid_times]}")
    print(f"  median of those: {np.median(other_valid_times):.2f} time units")

    # --- Plot --------------------------------------------------------------
    # Back to original units for a recognisable butterfly.
    true_plot = true * std + mean
    pred_plot = predicted * std + mean
    t_axis = np.arange(PREDICT_STEPS) * DT

    fig = plt.figure(figsize=(13, 5.4))
    fig.suptitle(
        f"Echo state network predicting the chaotic Lorenz system\n"
        f"free-running forecast stays valid for {valid_time:.2f} time units "
        f"before chaos takes over",
        fontsize=13, fontweight="bold",
    )

    # Left: the butterfly itself, true vs predicted.
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    ax3d.plot(*true_plot.T, color="#2563eb", lw=1.1, label="True Lorenz")
    ax3d.plot(*pred_plot.T, color="#ea580c", lw=1.1, alpha=0.85,
              label="ESN prediction")
    ax3d.set_xlabel("x")
    ax3d.set_ylabel("y")
    ax3d.set_zlabel("z")
    ax3d.set_title("10 time units, free-running\n(orange still traces a butterfly "
                   "even after it diverges)", fontsize=10)
    ax3d.legend(loc="upper left", fontsize=9)
    ax3d.view_init(elev=18, azim=-55)

    # Right: x(t) overlay, with the moment of divergence marked.
    ax = fig.add_subplot(1, 2, 2)
    ax.axvspan(0, valid_time, color="#16a34a", alpha=0.10,
               label=f"valid forecast ({valid_time:.2f} time units)")
    ax.plot(t_axis, true_plot[:, 0], color="#2563eb", lw=1.6, label="True x(t)")
    ax.plot(t_axis, pred_plot[:, 0], color="#ea580c", lw=1.6,
            label="Predicted x(t)")
    ax.axvline(valid_time, color="#dc2626", ls="--", lw=1.4)
    ax.annotate(f"diverges here\nt = {valid_time:.2f}",
                xy=(valid_time, true_plot[min(int(valid_time / DT),
                                              PREDICT_STEPS - 1), 0]),
                xytext=(valid_time + 0.4, 14),
                fontsize=9, color="#dc2626",
                arrowprops=dict(arrowstyle="->", color="#dc2626"))
    ax.set_xlabel("time (Lorenz time units)")
    ax.set_ylabel("x")
    ax.set_xlim(0, PREDICT_STEPS * DT)
    ax.set_title("x(t): prediction tracks the truth, then chaos wins",
                 fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="lower left")

    fig.tight_layout(rect=[0, 0, 1, 0.90])

    assets_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
    os.makedirs(assets_dir, exist_ok=True)
    for filename in ("output.png", "output.svg"):
        path = os.path.join(assets_dir, filename)
        fig.savefig(path, dpi=150)
        print(f"Saved {path}")

    print(f"\nTotal runtime: {time.time() - start_time:.1f} s")


if __name__ == "__main__":
    main()
