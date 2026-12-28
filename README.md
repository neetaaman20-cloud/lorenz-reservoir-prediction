# Predicting Chaos with a Reservoir Computer 🦋

**Can a neural network forecast a chaotic system — and for how long, before
chaos inevitably wins?**

This project trains an **echo state network** (reservoir computer) on the
Lorenz system, then cuts it loose to predict on its own. It tracks the true
trajectory for **6.49 time units** before diverging — roughly 6 Lyapunov
times, in a system where errors double about every 0.9 time units.

![Echo state network predicting the Lorenz system](assets/output.svg)

## The idea, simply

**Chaos.** The Lorenz system is three simple equations (originally a toy model
of atmospheric convection) whose solution traces the famous butterfly-shaped
attractor. It never repeats, and it is *sensitive to initial conditions*: two
starts that differ by a hair separate exponentially fast. That is the
mathematical reason weather forecasts have a horizon. The characteristic
error-doubling scale is the **Lyapunov time**, about 1.1 time units here.

**Reservoir computing.** A normal neural network trains every weight by
backpropagation. An echo state network doesn't bother: it uses a big
(500-neuron), sparsely connected, **completely random and fixed** recurrent
network — the *reservoir* — and trains only a linear readout layer on top.
Think of dropping stones in a pond: the input creates a rich pattern of
ripples in the reservoir, and the readout just learns to read the ripples.
Training is a single ridge-regression solve. No epochs, no gradients.

Two settings make the reservoir behave:

- **Spectral radius 0.8** (< 1): echoes of old inputs fade gradually instead
  of exploding or vanishing instantly — the network remembers the recent past.
- **Leak rate 0.16**: neurons update slowly, giving the network memory over
  the timescale the Lorenz system actually moves on.

## How it works

1. **Generate data** — integrate the Lorenz equations with RK4 (written out in
   the code, `dt = 0.01`), discard a settling-in transient, keep 120 time
   units for training and a separate segment for testing. Each coordinate is
   normalised to mean 0, std 1.
2. **Train the readout only** — feed the training trajectory through the
   reservoir, collect its states, and fit the next point `(x, y, z)` from
   those states with ridge regression (`numpy.linalg.lstsq` on the standard
   augmented system). The reservoir itself is never touched.
3. **Free-run** — from the end of the training data, the network predicts one
   step, feeds its own prediction back in as the next input, and repeats for
   10 time units without ever seeing the truth again.
4. **Measure** — the forecast counts as *valid* while the RMS error (in
   normalised units) stays below 0.5. The first step past that limit is the
   divergence point marked in the plot.

## Run it

```bash
pip install numpy scipy matplotlib
python lorenz_prediction.py
```

Runs in about 15 seconds on CPU, fixed seed, and writes
`assets/output.png` and `assets/output.svg`.

## Results (real numbers from the run above)

```text
Free-running forecast from the end of the training data:
  valid prediction time (error < 0.5): 6.49 time units
  (the Lorenz Lyapunov time is ~1.1 time units, so this is roughly 5.9 Lyapunov times)
  valid times from 5 other starting points: [3.73, 3.21, 4.21, 7.06, 3.51]
  median of those: 3.73 time units
```

Honest notes:

- **6.49 is the headline run, not a guarantee.** From five other starting
  points the valid time ranged from 3.21 to 7.06 time units (median 3.73).
  How long you last depends on where on the butterfly you start — near a
  wing-switch, even a tiny error flips the forecast to the wrong wing.
- **Time units are not seconds.** The Lorenz equations are dimensionless; a
  claim like "predicts 9.6 seconds ahead" only means something once you say
  what one time unit represents. Here, 6.49 time units ≈ 6 Lyapunov times is
  the meaningful statement.
- **After diverging, the prediction still looks like Lorenz.** The orange
  curve keeps tracing a butterfly — the network has learned the *climate*
  (the shape of the attractor) even when it loses the *weather* (exactly
  where on the butterfly the system is). That distinction is the whole story
  of chaos forecasting in one picture.

## Things to try

- Change `SPECTRAL_RADIUS` to 1.2 or `LEAK_RATE` to 0.5 and watch the valid
  time collapse — the reservoir's memory settings really matter.
- Shrink `N_RESERVOIR` to 100 and see how much sooner it diverges.
- Change `SEED` — some random reservoirs are luckier than others.
