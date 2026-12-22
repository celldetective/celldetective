How to tell whether cells are drawn to others or meet them by chance
====================================================================

This guide shows you how to view the positions of several populations
together, frame by frame, and how to test whether the cells of one
population (effectors, say) are drawn to those of another (targets), or only
meet them by chance.

Reference keys: :term:`neighborhood`, :term:`mask contact`

**Prerequisite:**

*   The populations are segmented and tracked: their tables
    (``trajectories_<population>.csv``) have ``POSITION_X``, ``POSITION_Y``,
    ``FRAME`` and, for the tests of motion, ``TRACK_ID``.


Why counting contacts is not enough
-----------------------------------

Effectors that wander at random still bump into targets, and if they then
stay on them (adhesion, a synapse), they pile up on the targets as attracted
effectors would. More contacts than expected under a uniform spread of the
cells does not tell the two apart.

Every test of this window compares the real effectors with the same tracks
made **blind** to the targets: all the effector tracks of a position are
shifted by one random offset, wrapping around the field. The shifted
effectors keep their speeds, turns, pauses and arrangement; only their link
to the targets is lost. Repeating the shift gives a band of what chance
alone produces (95% of the shifted copies), and a p-value.


View the positions
------------------

1.  In the control panel, select the wells and positions to study.
2.  In the **Analyze** tab, under **Positions**, click **spatial relations**.
3.  Click **view the positions**. Every population is drawn on one plane, one
    color each. Pick the **position**, move through the **frames** with the
    slider, and set a **trail** to draw the path of each cell over the last
    frames.


Test the attraction
-------------------

1.  Choose the **reference population** (the targets) and the **moving
    population** (the effectors), whose tracks are shifted.
2.  Check the **contact distance**: the distance between centres below which
    two cells touch. It defaults to the sum of the radii of the two
    populations, from their median areas. It must reach as far as the
    effectors catch the targets: blind effectors that grab a target they
    graze would otherwise look attracted.
3.  Check the analyses and click **Submit**. Each opens a table and a plot,
    the observed curve against the grey band of chance:

    *   **arrivals**: the fraction of the steps a free effector starts that
        end in contact, relative to blind effectors, per position and pooled,
        with a p-value. Time spent in contact does not count, so effectors that
        only stay long on the targets do not look attracted. This is the test
        to conclude on.
    *   **heading**: by distance to the nearest target, the mean cosine
        between the steps of free effectors and the direction of that target:
        0 for blind effectors, positive for effectors heading to it. The
        distance where the curve leaves the band is how far the effectors
        sense the targets.
    *   **nearest distances**: the fraction of effectors within each distance
        of the nearest target, G(r).
    *   **pair correlation**: the target-effector pairs at each distance
        relative to blind effectors, g(r): above 1 where the effectors gather,
        below where they keep away.
    *   **population distance**: the sliced Wasserstein distance between the
        two populations as wholes, frame by frame: below the band when the
        effectors gather in the region of the field where the targets are.

    The last three count the effectors already on the targets, so a long
    retention raises them as an attraction does: read them alongside the
    arrivals.
4.  To follow an attraction that builds up during the movie (a recruitment
    after the first kills, say), set **time windows**: each window is
    compared with the shifted tracks over the same frames, and the curves are
    colored from early to late.
5.  Click **Submit**. A progress window follows the computation, which takes
    minutes on many positions: its time grows with the number of cells, of
    frames and of **shifted copies**. **Cancel** stops it without any result;
    try a few shifted copies first.


Compare conditions
------------------

To compare the wells of an experiment (an antibody, a concentration, cognate
against non-cognate targets), set **separately per** to the condition
(``[Labels]`` of ``config.ini``) or to ``well``. Each value is tested on its
own positions against its own shifted tracks, since the band of chance
depends on the field (how many effectors, how fast they move). The curves
get one panel per value; the arrivals show the values side by side, each with
the ratio of every position, its pooled ratio and its band.

The positions, not the cells, are the independent replicates: compare the
conditions on the ratios of their positions, and select several positions
per well. A contact-based curve such as the pair correlation may stand above
1 in every condition, through retention alone; it is the difference between
conditions, and the arrivals, that tell attraction apart.

In Python, :mod:`celldetective.attraction` gives the same tests:
``arrival_test``, ``approach_bias``, ``nearest_target_distances``,
``pair_correlation`` and ``population_distance``, and ``per_condition``
to run any of them per condition. See
:ref:`ref_spatial_settings` for every option.
