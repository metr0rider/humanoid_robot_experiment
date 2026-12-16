"""Step 2: simulate the pendulum on the CPU, then check it against theory.

The pendulum is released at 0.6 rad and simulated for 5 s with native MuJoCo.
The script prints its angle every half second, then compares the period seen
in the simulation with the period computed by hand from the laws of physics.
If both agree, the model and the simulation can be trusted.

Run: python 02_simulate_cpu.py
"""

from pendulum import load_model, measured_period, pendulum_dimensions, simulate_cpu, theoretical_period

START_ANGLE = 0.6  # rad, about 34 degrees from the vertical
SECONDS = 5.0  # simulated time, not the time the computer takes

model = load_model()
# times and angles: one value per step of 2 ms, so 2 500 values each.
times, angles = simulate_cpu(model, START_ANGLE, SECONDS)

# Printing 2 500 lines would hide the result: print one step every 0.5 s.
steps_per_half_second = round(0.5 / model.opt.timestep)
print(f"Simulating {SECONDS} s ({len(times)} steps of {model.opt.timestep} s), start at {START_ANGLE} rad")
# range(start, stop, step): steps 249, 499, 749... that is t = 0.5 s, 1.0 s...
# (step 0 already ends at t = 0.002 s, hence the - 1).
for i in range(steps_per_half_second - 1, len(times), steps_per_half_second):
    print(f"  t = {times[i]:.2f} s   angle = {angles[i]:+.3f} rad")

# The check: the period measured in the simulation against the theory.
simulated = measured_period(times, angles)
# ** unpacks the dictionary: its keys become the named arguments
# rod_mass=..., ball_mass=..., length=..., ball_radius=...
computed = theoretical_period(**pendulum_dimensions(model), amplitude=START_ANGLE)
print(f"Period measured in the simulation: {simulated:.3f} s")
print(f"Period computed by hand:           {computed:.3f} s")
# The theory ignores the friction of the pivot (damping in the XML), so a
# small difference is expected; the format :.1% prints it as a percentage.
print(f"Difference: {abs(simulated - computed) / computed:.1%}")
