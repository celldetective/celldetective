Settings & Parameters
=====================

This reference page lists the configuration parameters for various Celldetective modules.

.. _ref_segmentation_settings:

Segmentation Data Import
------------------------

These parameters appear in the **Upload model** window when importing a pretrained model.

**General Settings (All Models)**

*   :term:`input spatial calibration`: The pixel resolution (in microns) of the images the model was *trained on*.
*   **Channel Mapping**: Map the model's expected inputs (e.g., "Channel 1", "Cyto", "Nuclei") to your experiment's channels. Select ``--`` to ignore.
*   **Normalization**:

    *   **Mode**: Check for percentile-based standard scaling (0-1). Uncheck for raw values.
    *   **Clip**: Check to clip values outside the chosen percentile range.
    *   **Range**: Min/max percentiles for normalization (e.g., 1.0 - 99.8).

**Cellpose Specifics**

*   **Cell Diameter** [px]: The average object diameter in the training data. If set to 30.0 (default), Cellpose assumes standard scaling.
*   **Cellprob Threshold**: Threshold for the confidence map (default 0.0). Lower values increase sensitivity.
*   **Flow Threshold**: Threshold for flow error (default 0.4). Lower values enforce stricter shapes.

.. _ref_runtime_segmentation_settings:

Segmentation Runtime Settings
-----------------------------

These parameters appear when applying a **generalist** model.

**StarDist** (Generalist)

*   **Channel Selection**: Map specific experiment channels (e.g., Nuclei) to the model's input.

**Cellpose** (Generalist)

*   **Channel Mapping**: Select "Cytoplasm" and "Nuclei" channels.
*   **diameter [px]**: Expected cell diameter. The :icon:`image-check,black` button
    next to the field opens the current stack with a red circle of that diameter
    drawn on it; move the slider until the circle matches the cells and press
    **Set** to write the value back.
*   **Flow/Cellprob Thresholds**: Adjust detection sensitivity and shape constraints on the fly.

.. _ref_tracking_settings:

Tracking Settings
-----------------

Accessible via the :icon:`cog-outline,black` button in the Tracking module.

**Trackers**

*   **bTrack**: Bayesian tracker using Kalman filters and visual features.
*   **trackpy**: Particle tracker based on Crocker-Grier.

    *   **Search range** [px]: Max movement distance per frame.
    *   **Memory** [frames]: Max frames a particle can disappear.

**Feature Extraction**
 
*   :term:`morphological features` & Intensity:

    *   **Standard**: ``area``, ``eccentricity``, ``solidity``, ``perimeter``, ``intensity_mean``, ``intensity_max``, ``intensity_min``, etc.
    *   **Advanced**: ``major_axis_length``, ``minor_axis_length``, ``orientation``, ``extent``, ``euler_number``, ``feret_diameter_max``.
    *   **Custom**: Any allowed function from ``skimage.measure.regionprops``.

*   **Haralick Texture Features**:

    *   **Target channel**: Channel to analyze (must be one of the loaded channels).
    *   **Distance**: Pixel distance for GLCM calculation (default 1).
    *   **# gray levels**: Number of intensity bins for quantization (default 256).
    *   **Scale**: Downscaling factor (0-1) to speed up computation.
    *   **Normalization**:

        *   **Percentile Mode**: Normalize intensities between min/max percentiles (e.g., 1% - 99.9%).
        *   **Absolute Mode**: Normalize intensities between fixed pixel values.
 
**Post-Processing**

.. list-table::
   :widths: 30 70
   :header-rows: 1

   * - Setting
     - Description
   * - **Min. tracklength**
     - Filter out tracks shorter than this number of frames.
   * - **Remove tracks... (Start)**
     - Remove tracks that do not start at the first frame.
   * - **Remove tracks... (End)**
     - Remove tracks that do not end at the last frame.
   * - **Interpolate gaps**
     - Fill missing detections (gaps) within a track using linear interpolation.
   * - **Extrapolate** (Pre)
     - Sustain the first detection's position backwards to the start of the movie.
   * - **Extrapolate** (Post)
     - Sustain the last detection's position forwards to the end of the movie.

.. _ref_neighborhood_settings:

Neighborhood Measurement Settings
---------------------------------

Accessible when selecting **Neighborhood** in Measurements.

**Population Configuration**

*   :term:`reference population` / :term:`neighbor population`: Select the two populations to analyze (can be the same for self-neighborhood).
*   **Filters**:

    *   **Status**: Restrict analysis to cells with a specific status (e.g., "Alive", "Positive").
    *   **Not**: Check the **"Not"** button (:icon:`alert-circle-outline,black`) to invert the status selection (e.g., Select "Alive" and check "Not" to target "Dead" cells).
    *   **Event Time**: Correlate measurements with a specific event (e.g., ``t_death``). This creates event-aligned neighborhood metrics.

*   :term:`cumulated presence`: If checked, computes the total duration (in frames or time) that a neighbor has been present within the defined threshold.

**Measurement Types**

*   **Distance Threshold**: Detects neighbors within a fixed radial distance from the cell centroid.

    *   **Distance [px]**: The radius of the neighborhood circle. Can add multiple distances.

*   :term:`mask contact`: Detects neighbors whose boundaries are within a specific proximity.

    *   **Distance [px]**: How far the masks of both populations are grown outward before the contact is evaluated: two cells are in contact when their grown masks touch or overlap, so up to a gap of about twice the distance between the masks. ``0`` requires the masks to touch. The :icon:`image-check,black` viewer shows both populations grown by the distance set with its **Outer edge** slider.

**General Options**

*   **Clear Previous**: If checked, removes all previously computed neighborhood columns from the data tables before saving new ones. Essential when re-running analysis with different parameters to avoid clutter.

.. _ref_survival_settings:

Survival Analysis Settings
--------------------------

Accessible via **Analyze > Plot Survival**.

**Data Selection**

*   **Population**: Target cell population, a pair population, or a pair population split by encounter (``<reference>-<neighbor> encounters (<neighborhood>)``): one unit per contact episode, with the times ``t_encounter`` and ``t_separation``.
*   **Time of Reference**: Start point (:math:`T=0`, e.g., ``t_firstdetection``).
*   **Time of Interest**: End event (e.g., ``t_death``).

**Filtering**

*   **Query**: Pandas query string helper (e.g., ``TRACK_ID > 10``).
*   **Cut obs. time [min]**: Censoring threshold.

**Clock**

*   **Survival against**: ``time`` (default), or, for each neighborhood computed for the population, ``time in contact`` (only the time the cell spends with at least one neighbor counts) or ``neighbors x time`` (each neighbor counts: two at once count double). Offered for single populations with a neighborhood.
*   **Event window [frames]** (encounter populations, e.g. ``targets-effectors encounters (contact_0_px)``): An event of a cell (e.g. ``reference_t_death``) belongs to an encounter when it happens during the contact or within this many frames after it. Default ``3``.
*   **Split shared events** (encounter populations): An event of a reference or neighbor cell belonging to several of its encounters (a target dying in contact with two effectors, an effector dying or dividing while touching two targets) credits each with its share, 1 / their number, the rest counting as censored, so that each event counts once. Default: unchecked, each encounter credited with the whole event.

**Visualization**

*   **Time calibration**: Frames-to-minutes conversion.
*   **Cmap**: Colormap for curves.

.. _ref_hazard_settings:

Hazard Model Settings
---------------------

Accessible via **Analyze > hazard model**, under **Survival**. See :doc:`/how-to-guides/advanced/relate-contacts-to-an-event`.

**Model**

*   **reference population**: Population whose event is studied; the populations with an event time (``t_*`` column) are listed.
*   **neighborhoods**: Neighborhoods (``inclusive_count_`` columns) to fit the model for, one fit each. Default: the first one. Optional: without a neighborhood, the model only takes the measurements of the cells and the conditions of the wells, and no contact covariate.
*   **event**: Event time column (``t_*``) of the reference population, with its ``class_*`` column. Default: ``t_death`` when present.
*   **covariates**: ``in_contact``, ``n_neighbors``, ``weighted_neighbors`` (from the ``intermediate_count_`` column), ``cumulative_contact``, ``ongoing_contact``, the measured ``contact_<channel>_mean`` columns (0 out of contact), the counts of every neighborhood (``inclusive_count_*``, ``intermediate_count_*``, ``exclusive_count_*``, 0 when the cell is not detected) and the numeric measurements of the cell (area, intensities, ...; their last value on a frame where the cell is not detected). Default: ``in_contact`` and ``cumulative_contact``.
    The conditions of the wells that differ between them (``[Labels]`` of ``config.ini``) are offered as ``<label> (each vs <value of the first well>)``: one indicator covariate per other value. A numeric condition is also offered as a continuous covariate, as ``<label>`` and ``log10(1 + <label>)``.
*   **fit separately per**: ``none`` (default) or a condition of the wells: one fit per value, each a series of the plot.
*   **select cells with query**: Pandas query on the reference table.

**Advanced parameters** (folded by default)

*   **follow from**: When each cell starts to be at risk: its **first frame** (default) or an event time column.
*   **lag [frames]**: Frames between the exposure and the interval of time it explains. Default ``0``.
*   **scan lags up to [frames]**: Also fit the model at every lag from 0 to this one, shown as a table and a plot of the hazard ratios against the lag, with the peak of each series marked when its ratio is clearly above 1. Default ``no scan``.
*   **fit the range of delays**: With the scan, also fit the range of delays [lo, hi] between the contact and the event, for the first neighborhood: the contact averaged over the frames lo to hi before each interval, every range up to the longest lag scanned compared by its likelihood. Shown as a table of the best range with a 95% interval for each end, a heatmap of the likelihood and a band on the lag plot. Default: unchecked.
*   **baseline per**: ``none`` (default), ``well`` or ``position``: strata of the Cox model, each with its own baseline hazard.
*   **penalty**: L2 penalty on the coefficients. 0.5 times the sum of the squared coefficients, whatever the number of cells and frames. Default ``0.5``.
*   **duration unit**: ``min`` (default), ``h`` or ``frame``, for ``start``, ``stop`` and the contact durations. Only used with the ratios per unit.
*   **time calibration (frame to min)**: Duration of a frame. Default: the experiment's.
*   **hazard ratio per standard deviation**: The ratio of each covariate that is not binary is per standard deviation, to compare covariates of different units. Default: checked.
*   **show the long table**: Also open the table the model is fitted on, for the first neighborhood checked.

**Event rates**

*   **event rate by level of each covariate**: Also read the event rate per frame at each level of each covariate checked, with the probability of the event in excess of the first level, as a table and a plot. The options below are shown once it is checked.
*   **levels**: One level per value of a covariate with up to this many values, else this many classes of equal counts. Default ``12``.
*   **frames with query**: Pandas query on the long table, e.g. ``in_contact == 1``. Default: empty, all the frames.

**Contact episodes** (needs the pair measurements)

*   **event after each contact episode**: Also relate the contact episodes of the first neighborhood to the event. The options below are shown once it is checked.
*   **window [frames]**: The event counts when it happens within this many frames. Default ``10``.
*   **after the**: ``end`` (default) or ``start`` of the episode.
*   **max gap [frames]**: Contacts interrupted for up to this many frames make one episode. Default ``0``.
*   **duration bins**: Edges of the classes of episode duration, in frames. Default ``1, 3, 6, 12, inf``.

.. _ref_spatial_settings:

Spatial Relations Settings
--------------------------

Accessible via **Analyze > spatial relations**, under **Positions**. See :doc:`/how-to-guides/advanced/test-attraction-or-chance`. The populations whose tables have ``POSITION_X``, ``POSITION_Y`` and ``FRAME`` are listed.

*   **view the positions**: Open a viewer of every population on one plane, one color each, with a position selector, a frame slider and a trail of the last frames of each track.
*   **reference population**: The cells the others may be drawn to (targets, say).
*   **moving population**: The cells whose positions and motion are tested (effectors, say); their tracks, shifted at random, give the blind cells.
*   **contact distance [px]**: Distance between centres below which two cells touch. Default: the sum of the radii of the two populations, from their median areas (20 without an ``area`` column).
*   **arrivals**: Fraction of the free steps that end in contact, relative to shifted tracks, per position and pooled, with a p-value (``arrival_test``). Default: checked.
*   **heading**: Mean cosine between the steps of free moving cells and the direction of the nearest reference cell, by distance (``approach_bias``).
*   **nearest distances**: Fraction of the moving cells within each distance of the nearest reference cell (``nearest_target_distances``).
*   **pair correlation**: Pairs at each distance relative to shifted tracks, g(r) (``pair_correlation``). Default: checked.
*   **population distance**: Sliced Wasserstein distance between the two populations, frame by frame (``population_distance``).
*   **separately per**: ``none`` (default), a condition of the wells that differs between them (``[Labels]`` of ``config.ini``) or ``well``: each analysis is run once per value, against its own shifted tracks, one panel per value (the arrivals side by side, with the ratio of each position).
*   **largest distance [px]**: Farthest distance of the curves. Default ``auto``: five contact distances.
*   **time windows**: Number of windows of the movie tested each on its own. Default ``1``, the whole movie.
*   **shifted copies**: Shifted copies of each position for the band of chance and the p-values. Default ``99``.

.. _ref_single_cell_measurements:

Single Cell Measurements
------------------------

Accessible via the **Analyze > Measure** tab.

**Isotropic Measurements**

Measurements taken within circular or ring-shaped ROIs centered on the cell.

*   **Radii [px]**: List of radii (e.g., ``10``) or rings (e.g., ``10-20``) defining the ROIs.
*   **Operations**: Statistical operations to perform within the ROI (``mean``, ``std``, ``sum``, ``median``, ``min``, ``max``).

**Contour Measurements**

Measurements taken within a band relative to the cell boundary.

*   **Distances [px]**: List of distances from the mask edge. Positive values are inside (erosion), negative values are outside (dilation). Pairs (e.g., ``(0, 5)``) define a band.

**Spot Detection**

Detection of intracellular spots (e.g., FISH probes) using Laplacian of Gaussian.

*   **Channel**: Target channel for spot detection.
*   **Diameter [px]**: Expected diameter of the spots.
*   **Threshold**: Sensitivity threshold for detection.
*   **Preprocessing**: filters to apply before detection (e.g., ``smooth``, ``denoise``).

.. _ref_segmentation_training:

Segmentation Model Training
---------------------------

Accessible via **Train > Segmentation Model**.

**Model Selection**

*   **Model Type**:

    *   **StarDist**: Best for round/convex objects (nuclei).
    *   **Cellpose**: Best for complex shapes and cytoplasm.

*   **Pretrained Model**: Initialize weights from an existing model (Generic or Custom).
*   **Model Name**: Unique name for the new model.

**Training Data**

*   **Training Data**: Folder containing images and masks (e.g., from an annotated experiment).
*   **Include Dataset**: Select a built-in dataset to augment training.
*   **Augmentation Factor**: Multiplier for data augmentation (rotation, flip, zoom). Default ``2.0``.
*   **Validation Split**: Fraction of data reserved for validation (e.g., ``0.2``).

**Hyperparameters**

*   **Learning Rate**: Step size for the optimizer (StarDist default: ``0.0003``, Cellpose default: ``0.01``).
*   **Batch Size**: Number of images per training step (default ``8``).
*   **Epochs**: Number of training iterations (StarDist default: ``100``-``500``, Cellpose default: ``100``-``10000``).

.. _ref_experiment_config:

Experiment Configuration (config.ini)
-------------------------------------

The ``config.ini`` file is created automatically when you set up a new experiment
(see :ref:`new-experiment-guide`).
It uses the standard INI format and is located at the root of the experiment folder.
Below is a complete reference of every section and key.

``[Populations]``
~~~~~~~~~~~~~~~~~

Declares which cell populations are included in the experiment.

.. list-table::
   :widths: 25 15 60
   :header-rows: 1

   * - Key
     - Type
     - Description
   * - ``populations``
     - string
     - Comma-separated list of population names (e.g. ``targets,effectors``).
       These names match the population folders created inside each position directory.

``[MovieSettings]``
~~~~~~~~~~~~~~~~~~~

Image-acquisition and stack geometry parameters.

.. list-table::
   :widths: 25 15 60
   :header-rows: 1

   * - Key
     - Type
     - Description
   * - ``pxtoum``
     - float
     - Spatial calibration: how many micrometres one pixel represents (default ``1.0``).
   * - ``frametomin``
     - float
     - Temporal calibration: the interval in minutes between two consecutive frames
       (default ``1.0``). For single-time-point data, leave at ``1.0``.
   * - ``len_movie``
     - int
     - Number of frames in the movie. Used as a fallback when automatic frame-count
       extraction fails. For variable-length stacks, set a conservative (lower) estimate.
   * - ``movie_prefix``
     - string
     - Filename prefix that stack files must start with to be loaded (e.g. ``Experiment``).
       Leave blank if filenames have no common prefix.
   * - ``shape_x``
     - int
     - Image width in pixels (default ``2048``).
   * - ``shape_y``
     - int
     - Image height in pixels (default ``2048``).

``[Channels]``
~~~~~~~~~~~~~~

Maps channel names to their stack index (0-based).
Each key is a channel name and each value is the integer index of that channel in
the multi-channel stack, or ``nan`` if the channel is not present.

**Example**

.. code-block:: ini

   [Channels]
   brightfield_channel = 0
   adhesion_channel = 1
   fitc_channel = 2
   cy5_channel = nan

Built-in channel names include ``brightfield_channel``, ``live_nuclei_channel``,
``dead_nuclei_channel``, ``effector_fluo_channel``, ``adhesion_channel``,
``fluo_channel_1``, ``fluo_channel_2``.
Custom channel names can be added during experiment creation.

``[Labels]``
~~~~~~~~~~~~

Per-well biological condition labels. Each value is a comma-separated list whose
length equals the number of wells in the experiment.

.. list-table::
   :widths: 25 15 60
   :header-rows: 1

   * - Key
     - Type
     - Description
   * - ``cell_types``
     - string
     - Cell type for each well (e.g. ``NK,NK,T-cell,T-cell``).
   * - ``antibodies``
     - string
     - Antibody used in each well (e.g. ``anti-CD4,anti-CD4,none,none``).
   * - ``concentrations``
     - string
     - Antibody or drug concentration for each well (e.g. ``0,100,0,100``).
   * - ``pharmaceutical_agents``
     - string
     - Pharmaceutical agent applied in each well (e.g. ``none,dextran,none,dextran``).
       Fields can be left blank (defaults to well index).

``[Metadata]``
~~~~~~~~~~~~~~

Additional experiment-level metadata.

.. list-table::
   :widths: 25 15 60
   :header-rows: 1

   * - Key
     - Type
     - Description
   * - ``concentration_units``
     - string
     - Unit for concentration values in ``[Labels]`` (default ``pM``).

**Full example**

.. code-block:: ini

   [Populations]
   populations = targets,effectors

   [MovieSettings]
   pxtoum = 0.325
   frametomin = 3.0
   len_movie = 120
   movie_prefix = Experiment
   shape_x = 2048
   shape_y = 2048

   [Channels]
   brightfield_channel = 0
   adhesion_channel = 1
   fitc_channel = 2

   [Labels]
   cell_types = NK,NK,T-cell,T-cell
   antibodies = anti-CD16,anti-CD16,none,none
   concentrations = 0,100,0,100
   pharmaceutical_agents = none,dextran,none,dextran

   [Metadata]
   concentration_units = pM


.. _ref_preprocessing_settings:

Preprocessing Protocols
-----------------------

Accessible via the **Preprocessing** module.

**General Correction Settings**

*   **Operation**:

    *   **Subtract**: Subtract the estimated background from the image.
    *   **Divide**: Divide the image by the background (flat-field correction).

*   **Clip**: (Subtract mode only) Clip negative values to zero after subtraction.
*   **Offset**: Camera black level. Taken off both the image and the background, by the model fit, the model-free and the local corrections alike: a division gives ``(image - offset) / (background - offset)``. A subtraction cancels it, so the field is only available for a division, or for a model-free correction optimized for each frame.
*   **Interpolate NaNs**: Fill missing or NaN pixels using neighboring values.

**Background Correction**

*   **Model Fit**: Fits a 2D surface (plane/paraboloid) to the background.

    *   **Model type**: ``paraboloid`` (best for curved illumination) or ``plane`` (best for simple gradients).
    *   **Threshold**: Standard deviation threshold to exclude cells/objects from the fit.
    *   **Downsample**: Factor to downsample images for faster surface fitting (default: 10).

*   **Model Free**: Computes a median background image from multiple positions or timeframes.
    
    *   **Stack mode**:

        *   ``timeseries``: Estimates background from the frames of the time range, in every position of the well.
        *   ``tiles``: Estimates background from all the frames (tiles) of every position of the well.

        The cells are masked in each frame before the frames are combined by a median.
    
    *   **Time range**: Specific frames to use for estimation (only in ``timeseries`` mode).
    *   **Threshold**: Standard deviation threshold to mask cells during estimation.
    *   **Optimization**:

        *   **Optimize for each frame**: If checked, scales the background in each frame by the coefficient that best fits it to the background pixels of the frame (least absolute deviations), computed exactly.
        *   **Coef. range**: Range the coefficient is kept within (e.g., 0.95 - 1.05). A coefficient out of it is set to the closest bound, with a warning in the log.
        *   **Fit radius**: Radius of the disk centred on the image over which the coefficient is fitted. Empty for the full frame.

**Local Correction**

*   **Distance**: The radial distance (in pixels) from the cell mask boundary used to estimate local background.

A local correction only rescales the pixels inside the cell masks. The isotropic measurements, which also cover the pixels around the cells, are made without it: only a model fit correction applies to them.
*   **Model**: ``mean`` or ``median`` of intensity within the boundary band.

**Channel Offset**

*   **Shift (h)/(v)**: Pixel shift (horizontal and vertical) to align the target channel with the reference.
*   **Viewer**: Use the :icon:`image-check,black` button to open the *Offset Viewer*. Use arrow keys to visually align the channels.

**Stack Registration**

The drift is estimated on one channel by Fourier phase cross-correlation and the same shift is applied to every channel. The shifts of each frame are saved next to the registered stack, in ``<stack>_registration_shifts.csv``. See :doc:`/how-to-guides/basics/register-stacks`.

*   **Channel**: The registration channel, on which the drift is estimated.
*   **Radius**: Radius (in pixels) of the disk, centred on the image, inside which the correlation is computed. Structures outside are ignored. Leave empty to use the full frame. Use the :icon:`image-check,black` button to set it on a frame of the current position.
*   **Tukey α**: Fraction of the disk smoothly faded to zero at its edge, between ``0`` (no taper) and ``1`` (Hann window). Default ``0.25``.
*   **Upsampling**: Sub-pixel precision factor: shifts are measured to 1/upsampling of a pixel (default ``10``).
*   **Downscale**: Block-averaging factor applied to the registration channel before the correlation; the rescaled shift is applied at full resolution (default ``1``, no downscaling).
*   **Flatten**: Radius (in pixels) of the Gaussian blur subtracted from the registration channel before the correlation, so that uneven illumination does not hide the drift. ``0`` disables it (default ``20``).
*   **Reference**: ``previous`` correlates each frame with the previous one and accumulates the shifts (default); ``first`` correlates each frame with the first frame.

.. _ref_signal_settings:

Signal Analysis
---------------

**Signal Mapping**

Configuration window for Deep Learning signal models.

*   **Required Inputs** (Left): The specific signals expected by the model (e.g., "Nuclei Intensity").
*   **Available Columns** (Right): The columns from your measurement table to map to these inputs.

.. _ref_event_annotation_settings:

Event Annotation
----------------

Configuration for the Single Cell Signal Annotator.

*   **Image Mode**:

    *   **Grayscale**: Single channel visualization.
    *   **Composite**: RGB overlay (requires channel selection and per-channel normalization).

*   **Rescaling**: Downscaling fraction (e.g., 0.5) to reduce memory usage during animation.
*   **Time Interval**: Playback speed (milliseconds between frames).
