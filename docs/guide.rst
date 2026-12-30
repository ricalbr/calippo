How calippo calibrates a photonic processor
===========================================

This page explains what is inside a universal photonic processor, how calippo describes it, and how it finds the parameters of a real chip from power measurements. It ends with what to do when a calibration does not converge. For installation and first examples see the README.

.. contents::
   :local:
   :depth: 1


The chip
--------

A processor with :math:`N` modes has :math:`N` waveguides side by side. Light enters from some of them, meets a mesh of interferometers, and leaves from all of them. The mesh multiplies the :math:`N` complex amplitudes of the light by a unitary matrix :math:`U`, and any unitary can be obtained by choosing the phases of the interferometers.

Two elements alternate along the chip:

- **Beam splitters**: two waveguides come close and exchange part of their light. An angle :math:`\sigma` describes each of them, and :math:`\cos^2\sigma` is the fraction of light that stays in its waveguide. The ideal value is :math:`\pi/4`, which is 50:50. A real one is somewhere between 45:55 and 55:45, and similar in nearby beam splitters.
- **Heaters**: a current :math:`I` warms a waveguide, the glass changes its refractive index, and the light is delayed by a phase. The power of the heater is what matters, so the phase grows with :math:`I^2`.

Two beam splitters with a phase between them make a Mach-Zehnder interferometer (MZI). The two meshes differ in where its heaters are:

- **Clements**: one heater between the two beam splitters (*internal* phase) and one in front of them (*external* phase). There are :math:`2N` layers of heaters.
- **Bell**: both heaters between the two beam splitters, one on each arm. There are only :math:`N` layers, so the chip is shorter and loses less light.

Both have :math:`N(N-1)` heater positions, and only :math:`(N-1)^2` of them change the output powers. calippo keeps the unused ones in every array, so that currents and phases always have :math:`N(N-1)` columns, and masks them.

Some Bell chips have a heater on every waveguide of every layer, :math:`N^2`, and use them all: ``Bell(n_modes, redundant=True)``. The added heaters have no phase of their own, because no output power needs it, but they warm the other waveguides. In the matrix :math:`X` below they are columns without a row.


The model
---------

From the currents to the output light:

.. math::

   \varphi_v = \varphi^0_v + \sum_a X_{va}\, I_a^2 \left(1 + \nu_a I_a^2\right),
   \qquad
   U = M_L\, D_{L-1}(\varphi)\, M_{L-1} \cdots D_0(\varphi)\, M_0 .

:math:`D_l` are the diagonal matrices with the phases of one layer of heaters, and :math:`M_l` the beam splitters between two layers. These are the parameters to find:

=====================  ======================  ==========================  =====================================================
Parameter              Name in the code        How many                    Meaning
=====================  ======================  ==========================  =====================================================
:math:`\varphi^0`      ``static_phases``       :math:`(N-1)^2`             Phases without any current, from fabrication errors
:math:`X`              ``xtalk``               see the README              Phase on *victim* v per squared current in *aggressor* a
:math:`\nu`            ``nl_factor``           :math:`(N-1)^2`             The response of a heater changes when it gets hot
:math:`\sigma`         ``sigma``               :math:`N(N-1)/2`            Splitting angle, one per MZI
=====================  ======================  ==========================  =====================================================

Almost all of them are in the cross-talk matrix :math:`X`: 113 of 178 in a Bell chip with 6 modes, 29 311 of 31 729 with 32 modes.

**Why the cross-talk has signs.** A phase is never the property of one waveguide. It is the *difference* between the two arms of an interferometer. A heater warms all the waveguides of its layer, the near ones more than the far ones, so what it does to an MZI is

.. math::

   X_{va} = h(\text{distance to the upper arm}) - h(\text{distance to the lower arm}).

If the upper arm is closer the coefficient is positive, otherwise it is negative. The sign is known from the layout before any measurement, and calippo never lets it change. The exception is a heater as far from one arm as from the other: 24 coefficients of 143 in Clements with 6 modes, 8 of 113 in Bell. There the two amounts of heat cancel, and small differences between the waveguides decide the sign. These coefficients are free.

**Non-linear heaters.** If the heater kept its resistance, the phase would grow exactly with :math:`I^2`. Gold gets more resistive when it is hot, so its :math:`\nu` is positive, and large: 40 to 80% at the current of a :math:`2\pi` shift. The two chromium chips made in Vienna go the other way: at full current their phase is 5 to 6% *smaller* than :math:`I^2` predicts, by the same amount in all the heaters. A single heater cannot do this, because its resistance grows with the temperature, so the cause is something common to the whole chip, like the current source or the glass. calippo keeps :math:`\nu` positive and does not model this effect, and these two chips stop at 0.9990.

**The heat profile.** On the measured chips the heat falls about as the inverse of the distance:

.. math::

   h(0) = A, \qquad h(d) = A\,\frac{\delta}{d} .

:math:`A = 0.093` rad/mA² and :math:`\delta = 0.22` describe the two chromium chips with 6 modes. The coefficients are differences of :math:`h`, so they fall about as :math:`1/d^2`. ``Mesh.compute_crosstalk_matrix`` builds the matrix of any mesh from these two numbers. A new model starts with it, and so do the simulated chips.


What a measurement can and cannot tell
--------------------------------------

A detector measures power, :math:`|U_{jk}|^2`, for each input :math:`k` and output :math:`j`. So the phases of :math:`U` are unknown, and a calibration can only be compared with the data through the amplitudes. calippo uses the amplitude fidelity

.. math::

   F = \frac{1}{N} \sum_{jk} |U_{jk}|\,|V_{jk}| .

It is 1 when the two matrices have the same amplitudes, but it is **not** near 0 when they are unrelated: two random unitaries already score 0.82 with 6 modes and 0.79 with 48.

============================  =================================================================
Test fidelity                 Meaning
============================  =================================================================
about 0.8                     Nothing learnt yet
0.90 to 0.99                  Converging: static phases found, cross-talk still rough
above 0.9985                  Good, on a measured chip
above 0.9999                  Good, on a simulated chip. The training aims at 0.99999
above 1                       A bug. Rounding in ``float32`` can give at most 1.000001
============================  =================================================================

Losses are different for each input and output, and are not part of the model. ``DataLoader`` removes them: it rescales rows and columns until they all sum to 1 (Sinkhorn normalization), then takes the square root. That is why ``u_exp`` must contain powers: with amplitudes the training runs without errors but stops early. A Bell chip with 6 modes stopped at 0.971 this way, and reaches 0.9997 with the right data.


How the training works
----------------------

The loss is the mean squared error between predicted and measured amplitudes, minimized with Adam. Done directly on all the parameters, this fails: from random phases a large mesh never leaves the random level. ``TrainingPipeline.run`` goes in steps.

.. figure:: figures/training.svg
   :width: 100%

   A simulated Bell chip with 12 modes, from random phases to 0.99999. The vertical axis is the error, 1 - fidelity.

**1. Start with two numbers for the whole cross-talk.** The static phases are random and the matrix :math:`X` is the heat profile above, with unknown :math:`A` and :math:`\delta`. With only two unknowns instead of thousands, the data is enough to find the static phases. Small batches of 256 samples make this step fast.

**2. Restart when the start was bad.** Some random phases lead to a dead end. If the loss stops falling at a low fidelity, new random phases are drawn. A large mesh needs patience: with 32 modes even a good start stays at the random level for 800 epochs, so the waiting time grows as :math:`N^2`.

**3. Free the parameters one group at a time.** Splitting angles above a fidelity of 0.98, the full cross-talk matrix and the non-linear factors above 0.99. The matrix is also freed when two numbers cannot do better, which on large meshes happens lower (0.94 with 32 modes).

**4. Repair or slow down.** When the loss stops falling, calippo looks for implausible cross-talk coefficients and resets them. If there are none it halves the learning rate. If this does not help and the fidelity is still below 0.99, a few static phases are wrong by exactly :math:`\pi`. The other parameters have adapted to them and nothing local can fix it, so the training restarts. It ends at the target, or when the learning rate cannot be halved any more.

Two details make one learning rate work for every size:

- **Units.** The learning rate is in radians per step. Each parameter gets the multiplier that converts it, so that all of them move the phases by similar amounts.
- **Decoupled steps.** Squared currents are never negative, so a change of the cross-talk also shifts the average phases. The step is taken on the average phases and on the cross-talk, instead of on the static phases and on the cross-talk. The model is the same, but the two no longer fight. Without this, 24 modes stopped at 0.9967.

An *epoch* in the log is one optimizer step on 1 to 4 minibatches, not a pass over the dataset.


Results
-------

**Simulated chips**, from random phases to 0.99999. Times are on a laptop CPU with 4 cores, without a GPU.

=======  ==============  ================  ==============  ================
Modes    Bell, epochs    Bell, time        Clements, ep.   Clements, time
=======  ==============  ================  ==============  ================
6        250 to 310      seconds           170 to 210      seconds
12       400 to 530      under a minute    450 to 540      1 to 2 minutes
16       700 to 720      about 2 minutes   760             about 7 minutes
20       890             7 to 14 minutes   890             about 30 minutes
24       1500 to 1700    about 7 minutes   1600            about 30 minutes
32       2650            about an hour     not tried       not tried
=======  ==============  ================  ==============  ================

The times are indicative: some of these runs shared the processor with others.

**Measured chips.** Best fidelity on samples that were not used for the training. Runs with different random seeds end at the same value, so it is a limit of the data or of the model.

=================================  ==============
Chip                               Test fidelity
=================================  ==============
Clements 6, chromium, PIC6810      0.9990
Clements 6, chromium, 2025         0.9990
Bell 6, chromium                   0.9998
Clements 8, chromium                0.9996
Clements 6, gold                    0.9999
=================================  ==============

A measured chip usually needs several random starts: from 4 to 30 on PIC6810, which takes less than a minute. The last two are harder. In 4000 epochs 2 runs of 4 converged on the chip with 8 modes, and 1 of 5 on the gold one in 3000: try other seeds.


When it does not converge
-------------------------

**The fidelity stays near 0.8.** With more than 20 modes this is normal at first: wait about 250 epochs with 24 modes and 900 with 32. Otherwise check the data:

- Does the chip have a heater on every waveguide, all with a current? Then it needs ``redundant=True``.
- Are the columns of ``currents`` in the order of the model? For Bell, layer after layer, from the top waveguide down. For Clements, all the internal phases column by column, then all the external ones.
- Is ``u_exp`` transposed? Rows are outputs and columns are inputs.
- Do the currents reach about 2π? If a heater needs much more or much less than 10 mA for it, set ``TrainingConfig(current_2pi=...)``.

**It stops between 0.95 and 0.98.** Check that ``u_exp`` contains powers and not amplitudes.

**It stops between 0.98 and 0.998 on a measured chip.** Look at ``random_starts`` and ``repaired_crosstalk`` in the training statistics. Many starts are normal on a measured chip. Many repairs in the same run mean that one heater does not behave like the others.

**The train fidelity rises while the test fidelity falls.** There are too few samples: use at least 1.25 per parameter (``chip.training_parameters``).


Using a calibration
-------------------

``export_calibration`` writes a pickle file with the four groups of parameters, and ``load_calibration`` reads it into a mesh of the same type and size. To program a unitary:

1. ``phases_from_U`` decomposes it into the phases of the mesh.
2. ``currents_from_phases`` inverts the model: it subtracts the static phases, solves the cross-talk, and undoes the non-linearity. Phases repeat every :math:`2\pi`, so many currents give the same matrix. It returns non-negative ones, as low as it can find.
3. ``chip(currents)`` predicts the amplitudes, as a check.

With ideal beam splitters every unitary can be reached. With real ones a few matrices are slightly out of reach, whatever the calibration.


Limits
------

- Only an even number of modes.
- Chips with a strong non-linear response (gold), or with heat that spreads far, often need several runs with different seeds.
- Heat stays in its layer of heaters. This is true for chips written with a femtosecond laser. Denser platforms would need a full matrix.
- Heaters that are not used by the model must have no current: their heat is not described. The exception is a Bell chip with ``redundant=True``, where every heater can be on.
- Clements above 24 modes and Bell above 32 modes have not been calibrated yet, and the times above are all on a CPU.
