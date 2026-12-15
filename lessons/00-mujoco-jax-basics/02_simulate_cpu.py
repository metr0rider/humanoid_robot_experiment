"""Step 2: simulate the pendulum on the CPU, then check it against theory."""

from pendulum import load_model, measured_period, pendulum_dimensions, simulate_cpu, theoretical_period

START_ANGLE = 0.6  # rad, about 34 degrees from the vertical
SECONDS = 5.0

model = load_model()
times, angles = simulate_cpu(model, START_ANGLE, SECONDS)

steps_per_half_second = round(0.5 / model.opt.timestep)
print(f"Simulating {SECONDS} s ({len(times)} steps of {model.opt.timestep} s), start at {START_ANGLE} rad")
for i in range(steps_per_half_second - 1, len(times), steps_per_half_second):
    print(f"  t = {times[i]:.2f} s   angle = {angles[i]:+.3f} rad")

simulated = measured_period(times, angles)
computed = theoretical_period(**pendulum_dimensions(model), amplitude=START_ANGLE)
print(f"Period measured in the simulation: {simulated:.3f} s")
print(f"Period computed by hand:           {computed:.3f} s")
print(f"Difference: {abs(simulated - computed) / computed:.1%}")
