# Interpretation guide

After the real run, answer these questions in `results/camelyon17/INTERPRETATION.md`, in your own
words and with the numbers from `RESULTS.md`.

1. How much does performance fall from internal to external validation, for each hospital?
2. Does calibration fail in a hospital where the AUC still looks acceptable? In which direction?
3. Which criteria are inconclusive? What would it take to settle them?
4. Does the ResNet beat the simple baseline externally, not only internally?
5. How many local patients are needed before updating helps reliably? Look at the share of draws
   that improve, not only at the median.
6. Do the worst slides and the most confident errors share a visible property?
7. Does the measured colour shift match the hospital that fails? Remember that this is an
   association in two hospitals, not proof of a cause.
8. Would you release this model in each hospital: yes, no, or only after local updating? Why?
