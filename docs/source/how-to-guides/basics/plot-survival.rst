How to plot survival between two events
---------------------------------------

This guide shows you how to generate Kaplan-Meier survival curves between two annotated events.

Reference keys: :term:`survival`, :term:`event time`

**Prerequisite:** You have segmented, tracked, measured, and annotated events for a cell population. At least two events must be defined (a start reference and an end event).


Configure the survival plot
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. figure:: ../../_static/figures/survival.svg
    :width: 100%
    :target: ../../_static/figures/survival.svg
    :align: center
    :alt: The Analyze tab, the survival options and the survival plot

    **Survival between two events.** The time from the first detection of each effector cell to its spreading, in the spreading demo.

#. Go to the **Analyze** tab and click **plot survival** (1).

#. Select the **population** of interest (2).

#. Set the **time of reference** — the event that marks the beginning of the observation window (e.g., ``t_firstdetection``) — and the **time of interest** — the event whose occurrence you want to measure (e.g., ``t_spread``) (3).

#. (Optional) Enter a query in **select cells with query** to filter the population (e.g., ``TRACK_ID > 10`` or ``treatment == "drug_A"``) (4), and a **cut obs. time [min]** to stop the observation at a given time.

#. (Optional) When a neighborhood was computed for the population, choose
   what the survival is measured **against**: ``time`` (default), or the
   ``time in contact`` with the neighbors of a neighborhood. The curve then
   gives the fraction of cells still without the event after so many minutes
   of contact: a cell that is seldom touched no longer looks resistant
   because it survives, and a curve that levels off means cells that resist
   the contacts. ``neighbors x time`` counts each neighbor, two at once
   counting double. In Python, ``compute_survival(..., exposure=column)``
   takes any column of what each frame adds to the clock (for the contacts,
   ``celldetective.hazard.contact_exposure``), and
   ``fit_cure_model`` measures the fraction of resistant cells where the
   curve levels off.

#. (Optional) To study each encounter of two cells on its own, choose a
   population such as ``targets-effectors encounters (contact_0_px)``: the
   pairs split into one unit per contact episode, so that a pair that meets
   twice gives two encounters. Each encounter has two times:
   ``t_encounter``, when the contact starts (unknown, and the encounter
   left out, when the pair is in contact from its first frame), and
   ``t_separation``, when it breaks (censored when the movie or a track cuts
   it). The events of the cells, such as ``reference_t_death``, count for an
   encounter only when they happen during it or within the **event window**
   after it, a death being seen some frames after the lethal hit; otherwise
   the encounter is censored at its end, and an encounter with an already
   dead cell is left out. Then:

   *   ``t_encounter`` to ``t_separation`` (the default) gives how long the
       contacts last. A figure also shows how they end: for each cause (an
       event of the reference cell, of the neighbor, or the cells
       ``detached``), the fraction of contacts it has ended by each
       duration, the other causes competing (a cumulative incidence), and a
       table lists every encounter with its duration and cause;
   *   ``t_encounter`` to ``reference_t_death`` gives how long a target
       survives once in contact with an effector.

   An event of a cell in contact with several others belongs to each of
   these encounters: a target that dies in contact with two effectors
   credits its death to both, an effector that dies or divides while
   touching two targets, its event to both. Check **split shared events** to
   credit each encounter with its share instead, 1 / the number of
   encounters the event belongs to, the rest counting as censored: each
   event then counts once in all, as if the cell responsible were one of
   those present at random. This applies to any event of the reference or
   neighbor cells, chosen as the time of interest, and to the causes of the
   end of the contacts: a shared event still ends each contact, its other
   share drawn apart, as ``reference death (others' share)`` for instance.
   The bands of that figure come from resampling the reference cells with
   all their encounters, as the encounters of a cell are not independent.

   In Python, ``split_pairs_by_encounter``, ``encounter_endings`` and
   ``fit_contact_survival(..., split_shared=True)`` in
   ``celldetective.events`` do the same.

#. Check the **time calibration** (frame to min) (5).

#. Click **Submit** (6).

For a full description of all fields, see the :ref:`Survival Analysis Settings Reference <ref_survival_settings>`.


Interpret the output
~~~~~~~~~~~~~~~~~~~~~

A window appears with the Kaplan-Meier survival curves.

*   **Single position**: A single survival curve for the selected position.
*   **Multiple positions**: Individual curves per position (with 95% confidence intervals) and a pooled curve for the well.
*   **Multiple wells**: Pooled curves per well for comparing conditions. Individual positions are shown without confidence intervals.

Switch the **grouping** between wells, positions or both (7). The buttons above the plot (8) toggle the legend, the log scale and the confidence intervals, export the figure and tabulate the survival values. Add or remove positions/wells from the plot with their checkboxes (9).