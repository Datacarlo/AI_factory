# Dates and observations

Dataset dates are expressed in business days. Divide by 252 to convert to years. Read the recipe for the simulation step and the contract for the observation dates.

A quarterly autocall tests redemption on its fixings. A barrier can be monitored at each grid point. Two simulation steps per business day give a step of 1/504 year. The seven historical heterogeneous multi-asset recipes use one step per business day (1/252 year). Their barrier recipe also specifies the monitoring frequency separately. Exact terminal transitions and closed forms can use calendar dates directly.

For an American option, the exercise grid approximates continuous exercise. For a Bermudan option, exercise dates are contract terms. The [schedule code](early_exercise_schedule.cuh) supplies dates to the pricing method.

## In this folder

- [early_exercise_schedule.cuh](early_exercise_schedule.cuh) — Maturity-aligned regular schedules for early-exercise simulations.
- [calendar.hpp](calendar.hpp) — Host-safe simulation calendars and validation shared by pricing front ends.
- [concepts.cuh](concepts.cuh) — Interfaces required by the numerical policies in this directory.
- [schedule.cuh](schedule.cuh) — Reusable terminal, regular, dense and calendar simulation schedules.
- [terminal_forward_exercise_schedule.cuh](terminal_forward_exercise_schedule.cuh) — Exact, time-inhomogeneous exercise transitions under the last-exercise bond.
- [time_configuration.cuh](time_configuration.cuh) — Market-independent conversion from integer contract days to model years.
