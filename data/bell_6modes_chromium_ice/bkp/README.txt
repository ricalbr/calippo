B6_20260210_amplitudes.pkl: src/calippo/B6_20260210.pkl as it was until 2026-12-27.

Its u_exp are amplitudes (the squares of each row sum to 1), but the code expects powers.
In src/calippo/B6_20260210.pkl u_exp is now squared. currents and u_the are the same.
Calibrations made with the old file are wrong. Do not train on it.
