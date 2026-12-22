# Changelog

All notable changes to Celldetective are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- A hazard model in the Analysis tab (`celldetective.hazard`) relates the contacts a
  reference cell receives to the hazard of one of its events, such as its
  death. It fits a Cox model with time-varying covariates: at each frame, being
  in contact, the number of neighbors, the contact time so far, the length of
  the ongoing contact and the contact-site intensities, as received up to that
  frame or an optional lag before, along with any measurement of the cell
  itself (area, intensities, ...), to tell whether the contacts matter beyond
  the state of the cell. Measuring exposure only up to each moment avoids the
  bias of comparing cells grouped by their total contact time, which a cell
  dying early cannot build up. Hazard ratios are given per standard deviation
  by default, so that covariates of different units compare. Checking several
  neighborhoods fits the model for each; one plot shows every ratio per
  covariate and neighborhood, coloured by whether its 95% interval lies above
  1 (higher hazard), below 1 (lower hazard) or crosses it (no clear effect).
  Wells or positions can get their own baseline hazard, and the long table
  (one row per cell and frame interval) can be shown and exported. The
  options that rarely need changing are folded under "Advanced parameters".
  "Fit separately per" repeats the fit for each value of a condition of the
  wells (a concentration, say), to compare the hazard ratio of a contact
  between conditions. The conditions of the wells can also enter the model as
  covariates: a numeric one (a concentration) as a continuous quantity, on its
  scale or a log scale, and any one by level, each value compared with that
  of the first well (e.g. 1 and 100 pM against 0 pM, or the antibody against
  none), without assuming a shape of the dose-response. A neighborhood is only
  needed for the contact covariates: a single population with an event can be
  analyzed from its measurements and the conditions of its wells. The penalty is a fixed
  weight on the partial likelihood, whatever the number of cells and frames.
  "Scan lags up to" fits the model at every lag up to a maximum and plots
  each hazard ratio against the lag, its peak marking the delay between a
  lethal hit and the moment the death is seen (`fit_hazard_per_lag`,
  `peak_lag`, with `significant=True` for the peaks clearly above 1).
  "Fit the range of delays" measures a delay that varies from cell to cell:
  the contact averaged over the frames lo to hi before each interval, every
  range compared by its likelihood, the best one with a 95% interval for
  each end, a heatmap of the likelihood and a band on the lag plot
  (`fit_delay_range`, `delay_range`).
- Event rates by level: the hazard window can read the event rate per frame
  at each level of each covariate (out of contact and in contact, by number
  of neighbors, by age of the contact, by class of a measurement), absolute
  and without a model, with the probability of the event in excess of the
  first level, e.g. the probability that a frame of contact kills, the other
  deaths set aside, its interval combined from those of the two rates
  (`event_rates`). The counts of any neighborhood can be covariates, e.g. the
  dead targets around a target from a target-target neighborhood split by
  status.
- Survival against contact exposure: the survival window can measure the
  survival of a population with a neighborhood against the time it spends in
  contact (or the number of neighbors times that time) instead of time, so
  that a cell seldom touched is not mistaken for a resistant one.
  `compute_survival` takes any per-frame column as the clock (`exposure`,
  e.g. `contact_exposure` of `celldetective.hazard`), for cells or pairs,
  and `fit_cure_model` fits the fraction of cells that never have the event,
  where the curve levels off.
- Encounters: the survival window offers each pair population split by
  encounter, one unit per contact episode, with the times `t_encounter`
  (the contact starts) and `t_separation` (it breaks, censored when the
  movie cuts it). The events of the cells count for an encounter only when
  they happen during it or within a window after it. From `t_encounter` to
  `t_separation`, the survival is that of the contacts, with a figure of the
  cumulative incidence of each cause of their end (an event of either cell,
  or the cells detached), the others competing; to `reference_t_death`, that
  of the targets while in contact (`split_pairs_by_encounter`,
  `encounter_endings`, `fit_contact_survival`). "Split shared events"
  credits an event of a cell in contact with several others (a target dying
  with two effectors, an effector dividing while touching two targets) to
  each encounter by its share (`compute_survival(..., share=...)`,
  `fit_contact_survival(..., split_shared=True)`), so that
  it counts once; the
  bands of the causes come from resampling the targets.
- `write_experiment` writes several wells of several positions each, with the
  conditions of the wells (concentrations, antibodies or any other quantity)
  in `config.ini`, so that a synthetic dose-response experiment can be
  analyzed like a real one.
- Pairs collapse into contact episodes in the table UI ("Collapse pairs in
  neighborhood", "Group by contact episode"): one row per run of frames a pair
  spends in the neighborhood, with its start, end, duration, the gap since the
  previous episode, whether the movie cut it, and its measurements reduced over
  it. Short interruptions can be bridged. The hazard model window plots the
  fraction of episodes followed by the event per class of duration.
- The synthetic effector-target movie can kill targets at random during their
  contacts (`death_probability`) or independently of them
  (`background_death`), to check an analysis on deaths caused, or not, by the
  contacts. With `death_delay`, a target killed by a contact goes on looking
  alive for that many frames before it is seen dead; the frame of the lethal
  contact is kept as `t_lethal_hit`.
- The synthetic movie can simulate richer killing mechanisms, each an option
  off by default: effectors that hit on their own (`per_effector_hits`) and
  help each other (`cooperativity`) or exhaust after each kill
  (`lethality_per_kill`), contacts that must last a few frames before they can
  kill (`contact_maturation`), resistant targets (`resistant_fraction`), the
  death of neighboring targets killing directly (`bystander_death`) or by
  attracting the effectors (`recruitment`), and a delay drawn from a range
  (`death_delay=(min, max)`). The ground truth records the cause of each
  death, the effector that killed and the kills of each effector.
- A demo notebook, `demos/synthetic_parameter_recovery.ipynb`, generates a
  synthetic effector-target experiment and analyses it with the API alone:
  threshold segmentation, tracking, measurements, death detection by threshold
  and step fit, target survival, contact neighborhood, pairs, contact episodes
  and the hazard model. It recovers the parameters of the simulation (cell
  numbers and sizes, motion, contact durations, the death probability per
  contact frame, the background death rate and the delay between a lethal
  contact and the death, found as the lag at which the contact hazard ratio
  peaks) and sets them against the true values. Its second part detects and
  measures each killing mechanism: cooperation from the hit rate by number of
  effectors, maturation from the hit rate by contact age, exhaustion from the
  kill history of each effector in the pair table, resistance with a cure
  model on contact exposure, the death of neighbors with a target-target
  neighborhood split by death status in adjusted Cox models, and the delay
  range by likelihood. It needs no download; its first part runs with the
  tests.
- `celldetective.attraction` tests whether effectors are drawn to the targets
  or only meet them by chance. The null model shifts all the effector tracks
  of a position by one random offset, wrapping around the field
  (`shift_tracks`): the effectors keep their motion and lose any link to the
  targets. `arrival_test` compares the fraction of free steps that end in
  contact with that of the shifted tracks, a permutation test per position and
  pooled; time spent in contact is not counted, so effectors that only stay
  long on the targets do not look attracted. `approach_bias` gives, by distance
  to the nearest target, the mean cosine between the effectors' steps and the
  direction of that target, against the band of the shifted tracks. Both take
  time windows, to date a recruitment that starts during the movie.
  Where the effectors are, against the same null: `nearest_target_distances`
  (the fraction within each distance of the nearest target, G(r)),
  `pair_correlation` (the pairs at each distance relative to shifted tracks,
  a cross-type g(r) that shows how far an attraction reaches) and
  `population_distance` (the sliced Wasserstein distance between the two
  populations, frame by frame).
- A "spatial relations" window in the Analysis tab, under "Positions": a
  viewer of every population on one plane, frame by frame, one color each,
  with trails, and the tests of `celldetective.attraction` between a
  reference and a moving population, each as a table and a plot against the
  band of shifted tracks, over the whole movie or time windows. "Separately
  per" runs them once per condition of the wells (or per well), each against
  its own shifted tracks, one panel per value; the arrivals show the
  conditions side by side with the ratio of each position, the replicates
  (`per_condition`).
- The synthetic movie can make effectors blind to the targets: `attraction`
  is the chance that a wandering effector heads for a target (one value per
  frame for a recruitment that starts during the movie), and with `capture`
  wandering effectors dock to the targets they bump into, so that contacts
  happen by chance alone. The demo notebook gains a third part that tells
  blind, attracted and late-recruited effectors apart from the images.
- The fit and local background corrections take the camera black level, as the
  model-free correction does: a division gives `(image - offset) / (background - offset)`,
  and a subtraction is unchanged, so the field is only available for a division, or for
  a model-free correction optimized for each frame. The offset defaults to 0 in the
  interface, and also applies to a fit correction at measurement time. A local division by a background that
  is not positive gives NaN.

### Changed
- The hazard model and spatial relations windows compute in their own process,
  behind a progress window with a "Cancel" button, instead of freezing the
  interface for the whole analysis. An analysis that fails no longer stops the
  ones after it.
- Contact neighborhoods, and the contact-site intensities of the pairs, read
  the label images one frame at a time instead of loading every frame: the
  memory they take no longer grows with the length of the movie. The movie is
  read the same way when it is not compressed (`locate_labels_lazy`).
- Contact and circle neighborhoods, their counts and the local background
  correction take a fraction of the time on fields with many cells.
- A list of preprocessing corrections runs in one progress window, as the process
  panel does, instead of one per correction. The status names the step, and the top
  bar shows the progress over the whole list.
- Stack registration flattens the registration channel before the correlation, by
  subtracting a Gaussian blur of 20 pixels. Uneven illumination, fixed to the camera,
  made it underestimate the drift of faint structures. The shifts of existing workflows
  can change slightly: set **Flatten** to `0` for the previous estimate. It adds to
  the time per frame, about 0.75 s at 2048 px without downscaling.
- A cell entering the field of view from the side has no first detection time
  (-1, still class 2). `status_firstdetection` says from which frame it is
  present. It is also left out of survival from the start of the movie, as it
  already was from its first detection.
- The measurement annotator no longer rebuilds a missing first detection without
  the image shape, which made cells entering from the side look observed. It
  only fills the status.
- The new event dialog of the annotators no longer offers to prefill "event",
  which wrote the same invented time (0.1) on every cell.
- Events found from conditions (*Classify data*, `classify_tracks_from_query`):
  - the `status_` column is the step built from the class and time, as for
    events found by a model, for every event type. The per-frame result of the
    condition is kept in `inst_status_` (transient events already did this);
  - a cell positive from its first observed frame is class 2 with no event
    time (-1) and an empty status, unless its arrival was observed: it is then an event with the time of
    its first detection. Frames before the first detection (extrapolated rows)
    are no longer read as negative;
  - a poor fit no longer leaves the cell class 2 and positive throughout: the
    median check makes it class 1, or class 2 with no event time and no status;
  - the default R² threshold of the GUI is 0.5, as in the library (it was
    0.75).
- Event detection with a model, for cells and pairs, and the event and pair
  annotators apply the same rule as events found from conditions: an event at
  or before the first frame where the cell (or pair) is observed is class 2,
  with no event time. The annotators warn when they apply it to a
  correction.
- A signal detection model records the frame interval of its training sets,
  which the event annotator now writes into the sets it exports. Detecting
  events in an experiment with another frame interval logs a warning, and so
  does reading a model input from a column that only contains its name.
  Models trained before are not checked.
- Survival counts an event at time 0, and a survival time of 0, instead of
  leaving them out; it logs how many cells it leaves out, by class.
- A cell first seen at frame 1 has a first-detection time of 0, the last frame
  without it, as for any later appearance (it was set to 0.01).
- Pair event detection runs in its own process with a progress window, like
  single-cell event detection, instead of freezing the window.
- The initial contrast of the image viewers, the signal and pair annotators and
  napari leaves out a border of 5% of the frame on each side, where
  registration leaves zeros that dragged the lower bound (and the slider range)
  down. All of them now open at the 0.1st-99.9th percentiles of the frame
  interior, so the annotators look like the stack viewer: they used the
  1st-99.99th percentiles of the whole movie, napari the 1st-99.9th. The slider
  still reaches the brightest pixel of the frame, border included, and so does
  the fourth click of the auto contrast button.
- The viewer that sets the distance of a mask-contact neighborhood shows what
  the computation uses: the masks of both the reference and the neighbor
  populations, each grown outward by the distance, in two colors. Cells are in
  contact where their grown masks touch or overlap. A single slider sets the
  distance on the outer side, from -30 to 0 px; it used to be the two-sided
  range of the contour measurements, which started inside the cells, and only
  the reference population was drawn.
- The event, interaction and phenotype annotators share one implementation of
  their movie controls, annotation options, new class dialog, export and save
  log, and the stack viewers share their frame reading, label lookup and line
  profile, so a fix in one window now reaches the others. Along the way:
  - the event annotator lists numeric signals only;
  - in an untracked phenotype table, a cell is selected by its ID and frame.
- napari correction viewers:
  - closing a viewer with edits that were neither saved nor exported asks
    first, in the segmentation viewer, the track viewer and the annotation
    corrector. It asks instead of napari's own close confirmation, so there is
    one question, whether the window is closed from its frame or from the
    *File* menu; `viewer.close()` called from code closes without asking;
  - a failure of the save and export buttons of these viewers is shown in a
    message box, instead of only in the log;
  - the event, interaction and phenotype annotators ask before closing with
    annotations, or a class added or deleted, that were not saved;
  - *Save the modified labels* writes only the frames edited since the last
    save, by hand or from the panels, instead of rewriting and renumbering every
    frame; the other frames keep the mask numbers the tables refer to. On a
    position that already has tracks, it says which frames it will write and
    saves only if accepted;
  - exporting an annotation counts as saving that frame only: closing still
    asks when other frames hold edits, and the next *Save the modified labels*
    still writes the exported frame. An edit undone or redone after a save
    counts as an edit;
  - the annotation export reads regions as the *Threshold* tab does:
    rectangles, polygons and ellipses in any shapes layer (the *ROIs* layer
    included), carried on from earlier frames or drawn in 2D for every frame,
    each exported as its bounding box. It used to read only rectangles drawn
    on the current frame in a layer named `Shapes`;
  - exporting corrected tracks says which event columns were computed before
    the correction, and how many detections in the saved table were added
    without measurements (a detection added, then removed, is not counted);
  - track corrections can be undone, one at a time back to the last export,
    with the new *Undo the last correction* button or Ctrl+Z;
  - *Save the modified labels* keeps the number of every cell on the frames it
    writes: only the pieces split off a merged label get new numbers, and a
    removed cell leaves a gap. `auto_correct_masks` takes `keep_labels=True`
    for this. Exported annotations are still renumbered from 1;
  - an annotation crop smaller than 256 pixels is padded to exactly 256 (an
    odd shortfall gave 257).
  - the double-click question says what the click will do, including the two
    cases that are not a propagation: label 0 removes the cell from that frame
    on, and the cell's own track is split there;
  - only one segmentation or track viewer can be open at a time: asking for
    another, on the same position or not, says which one is open and brings it
    to the front. Two viewers on a position could save over each other's
    corrections. The annotation corrector is not concerned.
- Image loading: a movie with both Z and time keeps its time points; each is
  the maximum intensity projection of its slices (they were flattened into one
  long time axis), with a warning. In a file with neither time nor Z, the
  channels are read as frames when their number differs from the channels of
  the experiment (the frames of a movie saved by tifffile without axes are
  labelled channels), and kept as channels when it matches, however many (more
  than 5 were always taken for time). Outside an experiment, the old rule
  applies.
- `tifffile` (>= 2024.8.30) and `dask` (>= 2024.8.0) are declared as
  dependencies. They decide how every movie is read and were only installed
  through other packages, at any version.
- `load_frames` applies its `dtype` argument, which was accepted and ignored.
  It now defaults to `None`, which keeps the type on disk, as before.

### Fixed
- A new installation on Python 3.10 or later crashed at startup: PyQt5 5.15.12, released on
  2026-12-22, crashes as soon as an application starts. It is excluded, with the
  PyQtWebEngine 5.15.8 released with it.
- Windows: the software could crash without a message after the threshold segmentation
  window, the measurement or pair annotators, or the measurement settings were closed. Qt
  kept a pointer to some of their freed widgets, which Windows then read for its
  accessibility tools.
- `shift_tracks` gave some cells the shift of another position when the tables
  of several positions were stacked without resetting their index, which broke
  their tracks.
- Computing neighborhoods over several wells or positions runs in one
  progress window, whose well, position and frame bars advance through the
  whole batch, instead of a window closed and reopened for each position and
  neighborhood.
- Measuring pairs no longer fails with "The truth value of an array with more
  than one element is ambiguous" when the neighbor lists of a table come back
  as arrays, with or without tracks.
- A position's movie loaded without a prefix is found by the movie prefix of
  its experiment; it was looked for as `Aligned*`. Contact-site intensities,
  measured with a neighborhood or with the pairs, were left out of every
  experiment whose movies are named otherwise.
- Computing a neighborhood twice with the same options gives the same result:
  the status options were rewritten by the first run, so that a second one
  with an inverted status inverted it again.
- The neighborhood field of the pair collapse dialog was labelled "neighborhod".
- A distance neighborhood within one population, computed from the GUI,
  counted every cell as its own neighbor (and as its own closest one).
- The counts and means of a neighborhood within one population at a distance
  of 2 px were saved as `..._self_contact_(effectors-effectors)_px` instead of
  `..._self_contact_2_px`, and could not be found back.
- Computing a neighborhood again without clearing the previous ones replaces
  it instead of writing its columns a second time under the same names.
- Local background correction at measurement time: a cell enclosed by others, with no
  surroundings to measure, gets NaN instead of stopping the measurement. A frame where the
  correction leaves every cell NaN no longer keeps the values of an earlier measurement,
  in any column measured in that channel. A custom measurement gives NaN for such a cell
  rather than measuring its neighbours.
- A fit background correction at measurement time also applies to the isotropic intensities
  of integer movies, where it was rounded or wrapped around.
- The isotropic intensities are measured without the local background corrections, which only
  rescale the pixels inside the cells: a circle or a ring mixed corrected and raw pixels.
- `intensity_radial_gradient` gives NaN for a mask whose pixels are all at its edge, such as a
  single pixel, instead of stopping the measurement of the position.
- `intensity_radial_gradient` and `intensity_center_of_mass_displacement_edge` count the sides
  of a cell that touch its bounding box as edges, except where the border of the image cuts the
  cell. They were ignored, which changed the values, and at times the sign of the gradient,
  mostly for small or straight-sided cells. Measure again to update these columns.
- Preprocessing:
  - a cancelled or failed correction no longer leaves a truncated `Corrected_`
    stack, nor loses the previous one: every stack is written through a temporary
    file. A cancelled correction can leave this `.tif.tmp` file in the movie folder:
    no movie prefix selects it, and it can be deleted;
  - Submit warns before correcting a stack that a previous correction wrote, as
    an empty movie prefix or the prefix `Corrected_` selects on a re-run, and shows
    the name of the new stack. The correction runs only if accepted;
  - the steps after the first read, position by position, the stack the first step
    wrote, rather than any stack starting with `Corrected`. A model-free step of a
    chain estimates its background once per well from all its positions, reading the
    movie of a position the first step did not process, with a warning;
  - wells with different numbers of positions: applying to all positions reaches
    every position of every well, instead of raising an error or leaving positions
    out silently;
  - errors now stop the correction with a message, where they looked like success:
    a threshold leaving no background pixel, which the fit answered with its
    starting values and the model-free correction with a stack of NaN; a well whose
    background could not be estimated, reported once the other wells are done;
    an unknown operation or model; an offset above the fitted background over the whole
    movie. In a list, the message says that the next steps were not run;
  - a measurement with a fit background correction skips a frame whose background
    cannot be fitted, with a warning naming the frame and channel, rather than dividing
    by the starting values of the fit. The intensities of that channel are NaN in
    that frame, including over the values of an earlier measurement, and the cells keep
    their rows and their other measurements;
  - a measurement with a fit background correction uses its **Downsample**, which it
    ignored;
  - **Add correction** on the **Local** tab of the measurements, which did nothing;
  - a division by a fitted background that is not positive gives NaN there;
  - the background fit leaves out the unknown (NaN) pixels of a frame, instead of failing;
  - `correct_background_model` uses its `activation_protocol`, which it logged but
    ignored;
  - the plane fit honours `downsample`, which it ignored;
  - `register_stacks` writes its shifts and log only when exporting, and the shifts
    only once the stack is written.
- `get_position_movie_path` picks the same movie on every file system when several
  match the prefix: the first one by name.
- Image loading: segmentation, measurements, tracking and the Qt viewers read
  each frame and channel where the file stores it, as napari does. This fixes
  movies stored channel by channel (Bio-Formats `DimensionOrder` `XYZTC`), Z
  with time, RGB time-lapses (X and colours were swapped), multi-file OME-TIFF
  sets (only the first file was read) and plain TIFFs with more pages than
  pixels on a side (read as one frame).
- Movies named `.tiff` or `.ome.tiff` are found. When several movies match the
  prefix, the first in natural order is used everywhere, with a warning (the
  file system chose, and the loops and the viewer could disagree).
- Opening a compressed movie, or any OME-TIFF written by Bio-Formats, in napari
  reads it frame by frame instead of loading it whole into memory.
- A warning names what is not read: the other positions of a multi-position
  file and the missing files of a multi-file set (read as zeros).
- Segmentation stops with a clear error when a frame cannot be read, instead of
  an `AttributeError`.
- A TIFF whose OME metadata cannot be parsed is read page by page, as frames,
  with a warning, instead of failing to open.
- A plain TIFF written by tifffile with padding axes of size 1 (e.g.
  `(1, 1, 834, Y, X, 1)`) is read as 834 frames instead of its first plane.
- Micro-Manager NDTiff movies (single and multi-file, Magellan tiles, aborted
  acquisitions) read the same pixels in the loops and in napari as in the
  viewer: their planes are not stored in file order, and planes never
  acquired are read as zeros, with a warning.
- Opening a movie in the viewer when the experiment declares more channels
  than the movie has shows a message giving both counts, instead of an
  uncaught `TypeError`.
- Event annotator: creating a new event class crashed (`AttributeError`).
- Annotators (event, interaction, phenotype):
  - submitting a cell whose class the options do not show (NaN) marked it for
    deletion. It now changes nothing;
  - the option of the previous cell stayed checked, and was applied when
    submitting a cell whose class the options do not show;
  - cancelling left the *correct* button enabled, sometimes on *submit*, which
    then applied to the cell annotated before;
  - rewriting an existing event class kept its old status column. The status
    is now derived from the new class;
  - deleting an event class left its time column behind;
  - resuming the movie after browsing frames while paused jumped back to the
    frame where it had paused;
  - without trajectories, the windows were built on an already closed window.
    The phenotype annotator is no longer shown then, and closing it stops the
    frame loader of its viewer.
- Interaction (pair event) annotator:
  - `.pkl` tables could not be read;
  - the log scale option crashed;
  - the first and last frame buttons disabled themselves after one use;
  - pair lines piled up on the plot frame after frame, and the line skipped
    the first frame of the reference cell;
  - the *Delete* and *N* shortcuts were never enabled;
  - after an annotation, moving to the next neighbor took two clicks;
  - a new pair event class was not selected, so the annotations went to the
    class shown before;
  - an invalid event time raised an error instead of falling back to *else*,
    as in the event annotator.
- Viewers:
  - the spot detection viewer ran the detection twice per click on *Set*;
  - the channel offset viewer loaded the stack twice;
  - viewers opened on a position without label images failed while being
    built (the spot detection viewer with an `IndexError`). They now close
    cleanly.
- The status of a class 2 cell ("else": no usable event time) is now the same
  wherever it is written: empty (NaN), since the cell may have changed before
  it was observed or have an unusable track. This includes a positive unique
  state, which has no onset: its per-frame result stays in `inst_status_`. Signal
  detection wrote a status of 2, and the event annotator wrote 0
  when it rebuilt the status column. Tables already classified keep their
  status until the events are detected or annotated again.
- An event at frame 0 kept a status of 0 throughout and was left out of
  survival without notice. A transition at or before a cell's first observed
  frame is now class 2 in events found from conditions, and an event annotated
  at or before the first observed frame of its track is class 2 in training
  sets.
- Transient events found from conditions missed a pulse still on at the last
  frame, and a cell positive throughout, and made them class 1 (no event).
- Pair event detection did not write the status column of the pairs, and
  failed on the pair table: interpolating its missing values kept the pair
  keys as both index levels and columns.
- `estimate_time` fitted a step to tracks with status 0 throughout, and made
  them events near the last frame. They are now left unchanged.
- `analyze_signals` with `plot_outcome=True` failed on a model with an empty
  channel, before writing the table.
- Training sets exported from the pair event annotator now record the frame
  interval, as those of the single-cell annotator do.
- Signal detection from the process panel gave a track removed by cleaning a
  false event at frame 0, and could not run a model with an empty channel. It
  now shares one implementation with `analyze_signals`: such a track gets no
  class.
- Shifting event times in the interactive signal viewer rebuilt the status
  from the time alone, so a cell without an event (time -1) got a status of 1
  throughout. The status now follows the class as everywhere else.
- Collapsing trajectories by status failed with recent pandas versions.
- Rows added by trajectory extrapolation or gap interpolation had no
  first-detection status, so the event annotator showed them with an empty
  status before the first detection.
- A two-population neighborhood with a 2 px distance (or a 2 px contact border)
  lost its distance from its column names: renaming the `_2_` population marker
  replaced every `_2_`, so `neighborhood_2_circle_2_px` became
  `neighborhood_(targets-effectors)_circle_(targets-effectors)_px`, and the
  neighborhood could not be found again by the pair tables, plots and
  annotators. Tables already computed with a 2 px distance keep the wrong names
  until the neighborhood is computed again.
- Survival from a reference event counted cells whose reference was not
  observed but kept a time, such as a cell entering the field of view from the
  side. They are now left out of it; their own event time is kept.
- A cell that appeared inside the field of view already past the condition, on
  its first frame, could be left out of survival from its arrival. It is now an
  event at its arrival, a change faster than the time resolution, with a survival
  time of 0.
- napari track viewer: a mask missing from the trajectory table was drawn with
  the highest existing track ID, so it looked like part of that track and a
  double-click on it moved that track's later masks. Untracked masks now get IDs
  past every track in the table (`relabel_segmentation`).
- napari track viewer: a double-click read the pixel next to the one clicked
  about half the time, so near the edge of a mask it did nothing or picked the
  neighbouring cell.
- Annotation export from napari:
  - a rectangle crossing the top or left edge of the frame exported an empty
    or wrong crop, padded with zeros. Rectangles are clipped to the frame, and
    one entirely outside it is skipped with a warning;
  - a `Shapes` layer holding a polygon as well as rectangles failed to export.
- *Plugins > Correct a segmentation annotation*: an image that cannot be opened
  is reported in a message box instead of only in the console.
- A movie whose dimensions tifffile cannot read no longer makes the stack
  viewers and the measurement settings fail with a `TypeError`, and the batch
  steps no longer use the frame count of the experiment for it: its pages are
  counted as frames of the experiment's channels, as they are read, with a
  warning. A file that cannot be opened is reported in a message box.
- *Supported file formats* (reference): describes how Z-stacks over time, the
  channel axis, RGB, Micro-Manager and multi-file sets are read, and the
  warnings; it no longer says Micro-Manager stacks are deinterlaced, nor that
  Bio-Formats exports read faster.
- Segmentation with several threshold pipelines merges their masks without
  StarDist. On an install without it, only the mask of the first pipeline was
  kept, with a warning in the console. The objects are paired as StarDist
  paired them, so masks merged with StarDist are unchanged.

### Removed
- `celldetective.utils.experiment`: `relabel_segmentation`,
  `relabel_segmentation_lazy`, `auto_correct_masks`, `load_tracking_data`,
  `get_position_table`, `tracks_to_btrack`, `tracks_to_napari`,
  `view_tracks_in_napari`, `control_tracking_table` and `_view_on_napari`,
  unused copies of the functions in `celldetective.utils.mask_cleaning`,
  `celldetective.utils.data_loaders`, `celldetective.utils.data_cleaning` and
  `celldetective.napari.utils`; import them from there.
  The `relabel_segmentation` copy still gave an untracked mask an existing track
  ID.
- `celldetective.measure.write_first_detection_class`, an unused copy of
  `celldetective.tracking.write_first_detection_class` with another convention.

### Documentation
- A new guide, *How to relate contacts and other quantities to an event with a
  hazard model*, walks through the hazard model window, the long table and the
  contact episodes, explains the immortal-time bias and reverse causation the
  model guards against, what it cannot show, and how to check an analysis on a
  synthetic experiment.
- The Table Explorer page documents the collapse of pairs, by pair, by
  reference or by contact episode, and the columns of the episode table.
- The mask-contact neighborhood is described as it is computed: both
  populations grown outward by the distance, in contact when the grown masks
  touch or overlap. The guide to measure interactions shows the new viewer.
- New figures: the mask contact viewer, the hazard model window with its
  forest plot, the contact episodes, and the pair collapse. They are captured
  on a synthetic experiment written by
  `docs/figures/capture/make_contacts_experiment.py`.

## [1.6.5] - 2026-10-05

### Added
- The movie prefix of the experiment configuration suggests the prefixes the
  experiment actually holds. The names of the stacks sitting in the movie
  folders are cut around their separators and their numbering, and the pieces
  that select a stack in the most positions are offered as completions, from
  the field or from the button next to it. A line under the field tells what
  the prefix typed matches, so a prefix leaving positions without a movie, or
  matching several stacks in one, is seen there rather than at the first
  segmentation.
- Image viewers have an auto contrast button next to the contrast slider. As
  in Fiji, each click narrows the contrast to the 1st-99th percentiles of the
  pixels in view (the zoomed region) within the current limits, peeling off outliers such as the diverging
  values of a background division; the fourth click restores the full range.
- The model-free background correction can optimize its coefficient over a
  disk centred on the image, set by a fit radius tuned on a frame. Dark field
  edges such as a diaphragm close to the camera black level no longer drive
  the coefficient.

### Changed
- Applying the model-free background correction is faster and lighter. The
  optimal coefficient is no longer searched on a grid but computed exactly, as
  the median of the frame to background ratios weighted by the background: the
  *Nbr of coefs* option is gone, and the coefficient range only bounds the
  coefficient, a warning telling when it is reached. *Interpolate NaNs* runs
  once on the background, then on a corrected frame only if NaNs are left in
  it. On 2048 x 2048 frames, a frame takes about 1.5 s instead of 7.5 s, and
  22 s instead of 39 s when every frame still has NaNs to interpolate. The corrected
  frames are written to disk as they come instead of being held in memory for
  the whole movie.
- In *timeseries* mode, the model-free background masks the cells in each frame
  of the time range before taking the median over time, as *tiles* mode does,
  instead of masking them in the average of the frames. A cell passing through
  in one frame was blurred in the average, often below the threshold, and ended
  up in the background.
- The model-free correction preview corrects five frames spread over the movie
  instead of all of them.
- The background shown by the QC button of the model-free correction is the one
  applied: camera offset subtracted, NaNs interpolated if asked.

### Fixed
- Answering *yes* to "No labels can be found for this position. Do you want to
  annotate from scratch?" wrote the empty labels transposed on any non-square
  image (`shape_x` rows by `shape_y` columns). Every later write into them then
  failed to broadcast: segmenting or thresholding the frame from napari, and
  correcting a mask. The labels now have the shape of the movie.
- Thresholding the frame from napari inside a region of interest raised
  `operands could not be broadcast together` when the labels of the position did
  not have the shape of its movie. The region is now drawn at the shape of the
  image, and a position whose labels do not match it says so and what to do
  about it.
- The threshold configuration wizard kept its histogram — and with it the range
  of the threshold slider — on the channel it opened with: picking another
  channel changed the image but not the intensities the threshold was set on.
  The histogram now follows the viewer once its sliders rest, both when the
  channel changes (the threshold is set afresh, the intensity domain being
  another one) and when the frame does (the threshold being tuned is kept).
- A value label sitting over a handle at either end of a range slider — the
  contrast slider of every viewer at its minimum, for one — lost its first digit
  (`).00` for `0.00`): superqt centres the label on its handle, leaving half of
  it outside the widget, where Qt clips it. Such a label is now moved back just
  inside.
- The single-frame segmentation panels of the napari viewer stretched their rows
  apart to fill the height of their tab: the slack now goes to the bottom of the
  panel, as it did before the two panels were put in tabs.
- The model-free background correction preview now subtracts the camera
  offset, as the correction itself does.
- A model-free background correction coming after another step of the
  preprocessing protocol estimated its background on the raw movie while
  correcting the output of the previous step, e.g. a registered movie. It now
  estimates it on the movie it corrects.
- A model-free background correction overwriting its movie, as every step after
  the first one of a protocol does, wrote straight over it: a crash on the way
  left it truncated. It now writes a temporary file that replaces the movie once
  complete, as the other corrections do.
- `correct_background_model_free` stops when its progress callback cancels the
  background estimation, instead of skipping on to the next well.
- Every frame past the first of an ImageJ hyperstack larger than 4 GB failed
  to load with `list index out of range`, and segmentation skipped the position,
  while the frame count and the napari viewer worked. Fiji writes such a stack
  with a single IFD and the pixels stored contiguously after it: the frames are
  now read from a memory map of the series, the stack being recognised as such
  once rather than at every frame.
- On non-square movies, the width and the height of the images were swapped in
  three places, each building its own shape from `shape_x` and `shape_y`:
  - tracking tested the first detection of each cell against the wrong edges
    (`class_firstdetection`);
  - the neighbourhood measurements were given the wrong image shape;
  - the `radial_distance` to the centre of the image centred X on the height and
    Y on the width.

  The image shape is now read in one place. `radial_distance` values measured on
  a non-square movie change; square movies are unaffected.
- The background correction by model fit and the channel offset correction
  warned about an empty or invalid threshold or shift, then added the
  correction (or started its preview) with no value all the same; it failed at
  the run. They now stop at the warning, as the model-free correction does.
- A preview of a background or channel offset correction was recorded in
  `log_preprocessing.txt` as if it had been applied to the position. Only
  exported corrections are recorded.
- Running a segmentation model on a frame from napari, with labels that do not
  have the shape of the movie, failed with a broadcasting error once the
  inference was done. It is now refused beforehand, saying why, as the
  threshold segmentation already did.
- Measuring a position with neither a table nor labels failed with a
  `TypeError`. The log now says there is nothing to measure.
- Isotropic (position-based) measurements were only computed on tracked
  tables. On a position measured before tracking, or with a table without
  `TRACK_ID`, the radii were dropped silently and the run reported success
  without their columns (#19). They are now centred on the centroids of the
  masks when there is no table, and on the positions of the table otherwise.
- A model or demo download that was cancelled from its progress window, or
  interrupted during the extraction, left a half-written folder behind. It was
  taken for the installed model, never downloaded again, and failed at every
  load with an obscure error. Archives are now extracted into a staging folder
  moved into place once complete, a file shorter than the size the server
  announced is refused, and the temporary archive is removed whatever happens.
- A Cellpose model downloaded on Linux could have its weights replaced by its
  licence, and failed to load with `Weights only load failed ... Unsupported
  operand 67`. The weights file of a model folder was picked by a pattern that
  the licence matched too, and the first match was taken, in the order the folder
  happened to list them. The weights are now picked by name, whatever the order.
  A model already broken this way is not downloaded again by itself: delete its
  folder (e.g. `models/segmentation_generic/CP_cyto3`) and it is fetched anew.
- The line under the movie prefix field read "One stack in each of the 1
  positions" on a single-position experiment.
- The documentation showed version 1.5.0b16: it read a stale copy of the
  generated `_version.py` kept in the repository. The version now comes from
  the git tags, and the file is no longer tracked.

### Documentation
- *UI Menus & Shortcuts* has an *Image Viewers* section: the stack viewer of a
  position and its controls, the line profile and the new auto contrast
  button, with a figure. The model-free correction guide points at the auto
  contrast button for its preview, a step it was missing.
- *Change the movie prefix*, a new section of the configuration editor guide,
  covers the suggested prefixes and the line telling what a prefix matches,
  with a figure; the registration guide and *Troubleshooting* link to it.
- *Measure* says where the position-based measurements are centred, with and
  without tracking.
- The single-frame segmentation section of *Segment* is written around the two
  tabs of the panel: **Model** for a segmentation model and the new **Threshold**
  for the pipelines of the threshold configuration wizard, with the region of
  interest, the *Replace the labels in the region* and *Also the following
  frames* options, and what is remembered for the experiment. Both figures are
  captured from the current interface — the model tab on the RICM demo, the
  threshold tab on the nuclei of the ADCC demo, inside two regions drawn on the
  frame.
- The threshold wizard guide no longer says a configuration has to be uploaded
  again every session: the last one used for each population is recorded in
  `configs/last_threshold_configs.json` and loaded again with the experiment. It
  also points at the napari route for trying a pipeline on one frame.
- A *Skipped positions* section in *Troubleshooting* lists the reasons a position
  is skipped, as the progress window now names them.
- The viewers of the background correction, the texture, position and spot
  measurements were captured again, the local one showing the clipped contrast
  label.
- Icon names corrected against the code across the guides: the napari view button
  of the **SEGMENT**, **TRACK**, **MEASURE** and **DETECT EVENTS** rows is
  `eye-check-outline` (it was written as `eye`, `eye-outline`, `eye-check` or the
  non-existent `eye-outline-check`), and the button next to Cellpose's
  **diameter** is `image-check`, which opens the stack with a circle of that
  diameter rather than an "Interactive Diameter Estimator".

## [1.6.4] - 2026-09-20

### Added
- Threshold segmentation can be applied from inside the napari correction
  viewer, the counterpart of the frame segmentation plugin for the classical
  pipeline. One or more configurations written by the threshold configuration
  wizard are applied to the frame the time slider is on, either to the whole
  frame or only within regions of interest drawn as napari shapes, so a
  configuration can be tried where it is hard to get right before a full run.
  The configurations are the files the batch pipeline reads, applied the same
  way, and the ones last used for a population are remembered in the
  experiment.

### Changed
- Batch processing starts faster: the heavy imports of a worker are deferred
  or skipped, and IPython is no longer imported in worker processes at all.
- A position skipped for want of its labels, its configuration or its
  segmentation model now says so, naming the reason, instead of failing the
  run with a generic "Process exited unexpectedly."

### Fixed
- Integer sliders showed at most 99 whatever their value (e.g. 300 epochs, a
  max signal length of 128, the time slider of the viewers on movies of more
  than 100 frames): superqt never passed the slider's range to its label. All
  integer sliders now come from `celldetective.gui.base.sliders`, whose label
  follows the range.
- The value labels of the decimal sliders lost their first digit (`).500`,
  `0000` for a threshold of `2.0000`): they are now sized for the decimals
  they show.
- Typing a decimal value with a comma in a slider label no longer raises an
  error.
- The **Min %** / **Max %** fields of the channel normalization (model upload
  and training windows) were too narrow to show `99.99`.
- The viewer opened from the **Fit** background correction listed the channels
  as "Channel 0, 1…" and did not select the channel on display: it now shows
  the channel names, on the displayed channel.
- The **Local** background correction showed a *Downsample* field that it
  ignores; the field is now hidden there.
- The registration ROI viewer showed black images, and the napari frame
  segmentation panel was too large.
- Every labeled float slider raised `AttributeError: 'SliderLabel' object has
  no attribute 'lineEdit'` on superqt 0.7.8 and later, which took the viewers
  and the control panel down with it: superqt turned the slider label from a
  spin box, which owns a line edit, into a line edit. No version is pinned, so
  both are handled.
- The value labels at the ends of a range slider, the contrast slider of every
  viewer among them, were stretched to more than twice their width: they were
  sized for the widest number the field accepts rather than for the value they
  show.
- The segmentation warm-up could deadlock on the import lock when TensorFlow
  and torch were imported from two threads at once.

### Documentation
- New annotated figures, captured from the current interface on the demo
  projects: background correction (local and fit), mask-based, contour,
  texture and position-based measurements, spot detection, the threshold
  configuration wizard, model upload, tracking settings, segmentation and
  event model training, conditional classification, event annotator settings,
  survival and synchronized signal plots. They replace the screenshots of
  earlier versions (some taken on macOS) and illustrate how-to guides that had
  none.
- How-to guides corrected against the code: buttons are named by their icon
  and label (e.g. the settings button of the **MEASURE** row, not a "Measure
  tab"; **Save**, not **Set**), the local correction changes the intensity
  columns instead of adding suffixed ones, contour bands are set in the **Set
  distances** window, *Recompile* reinitializes the weights of a pretrained
  event model, the event annotator's playback speed is set in the viewer, and
  the threshold wizard's filters are removed with the delete button.
- The figure capture scripts (`docs/figures/capture`) also run on Linux/X11,
  rendering each window with an Ubuntu title bar, and record the rectangles
  of the widgets a figure points at.

## [1.6.3] - 2026-09-19

### Fixed
- Threshold segmentation failed on every frame with
  `name 'interpolate_nan' is not defined` whenever the target channel held NaN
  pixels (for instance after a background correction). The import had been
  lost in the v1.5.0 import cleanup; a regression test now covers NaN frames.

## [1.6.2] - 2026-09-19

### Fixed
- The documentation build on Read the Docs failed with Sphinx 9, which
  `sphinx-hoverxref` does not support: the docs build now installs
  `docs/requirements.txt`, which pins Sphinx below 8 without affecting the
  package's own dependencies.

## [1.6.1] - 2026-09-19

### Fixed
- The documentation failed to build on Read the Docs, which no longer offers
  `ubuntu-20.04`: it now builds on `ubuntu-24.04` with Python 3.11.

## [1.6.0] - 2026-09-19

### Added
- **Stack registration** in the Preprocessing module: the drift of each
  position is estimated on one channel by Fourier phase cross-correlation of
  Tukey-windowed frames (sub-pixel, optional downscaling, against the previous
  or the first frame) and applied to every channel. A viewer sets the
  correlation disk and taper on a frame of the current position. The shifts of
  each frame are saved next to the registered stack
  (`<stack>_registration_shifts.csv`) and the step is logged in
  `log_preprocessing.txt`.
- **Configuration editor** rebuilt around the content of `config.ini`: a
  *Settings* tab (one form per section), a *Well labels* table (one row per
  well, labels can be added, renamed and removed, blocks pasted from a
  spreadsheet) and a *Metadata* table. Saving reloads the configuration in the
  control panel.
- **Help panels**: the help buttons open a single window that asks its
  questions in turn, keeps the answers in view, can go back, and ends on a
  suggestion with a link to the matching page of the documentation.
- **Table Explorer**: a header with the size of the table and a strip of tools
  (plot, distributions and statistics, collapse tracks, query, copy, delete,
  save), a line describing the selection, a right-click menu on the column
  headers, copying cells with `Ctrl+C`, and the actions regrouped in *Edit*,
  *Table*, *Math* and *Plot* menus.
- The p-value and effect-size tables explain how to read them: each cell
  compares its row to its column, and mirror cells test the opposite direction.
- Event detection models scan tracks longer than their input with overlapping
  windows and report the earliest detection, instead of failing. Training cuts
  longer annotated signals to the model length.
- A button restores the cell size a segmentation model was trained on in the
  model parameter dialog.
- The napari annotation corrector (*Plugins > Correct a segmentation
  annotation*) offers the single-frame segmentation panel too, reading the
  channels from the annotation's sidecar.
- Segment a single frame straight from the napari correction viewer: a
  `FrameSegmentationPanel` docked on the right offers model selection, one
  dropdown per model input slot, and the inference parameters that model type
  actually takes. The run happens on a worker thread, with progress indication
  and cancellation, and writes into the `segmentation` layer only - nothing
  reaches disk until the labels are saved, and nothing is written back to
  `config_input.json`.
- `prepare_segmentation_model()` and `segment_frame()` split the setup and
  per-frame halves of `segment()`, so one loaded model can be reused across
  frames that do not arrive as a single stack.
- `segment()` gained `selected_channels`, `target_cell_size` and `diameter`
  arguments, which override what the model configuration stores, and
  `use_stored_mapping`, which opts into what it stores.
- Training a StarDist model pads images smaller than the patch size instead of
  failing, and deepens the U-Net (up to three levels) when the median object is
  larger than the network's field of view.

### Changed
- **Python 3.9 or newer is required** (`python_requires=">=3.9"`), and btrack
  is pinned to `>=0.7,<0.8`.
- The *spatially* selection mode of the plotting windows is only offered when
  the experiment metadata holds stage coordinates for the positions shown.
- New visual style across the interface: buttons, checkboxes, collapsible
  blocks, menus, progress bars, tooltips (only shown on items too long to be
  read) and matplotlib figures.
- The splash screen reports what is loading and closes if the start-up fails.
- `class_id` (the mask label) is never interpolated by the track
  post-processing, so no mask is invented for interpolated positions.
- Tracks left without any mask are dropped when the napari track viewer opens
  and on export.
- **`segment()` can now honour two settings it used to ignore**, matching what
  `SegmentCellDLProcess` has always done, so the library and the pipeline return
  the same masks for the same model: the `selected_channels` mapping stored in
  the model's `config_input.json`, and the `cell_size_um` /
  `target_cell_size_um` rescaling. Both live in the model directory, which is
  installed once and shared by every experiment, so applying them by default
  would let a mapping saved while working on one experiment change the result of
  a `segment()` call made for another. They are opt-in: pass
  `use_stored_mapping=True` for pipeline parity, or `selected_channels` /
  `target_cell_size` to set them explicitly. Existing calls are unaffected.
- `CUDA_VISIBLE_DEVICES` is now set only while a segmentation model is being
  built or run, and restored afterwards, instead of being left pinned for the
  lifetime of the process. `segment_frame()` re-applies the device choice its
  model was prepared with, so `use_gpu=False` holds even if the framework defers
  creating its device context until the first prediction.

### Fixed
- StarDist segmentation no longer hangs at 0 % on large or elongated frames:
  frames up to 12 MP are predicted in a single pass, and larger ones get their
  tile overlap computed analytically instead of by StarDist's receptive-field
  probe. Transfer learning from a large-grid model no longer hangs either.
  Inference now rescales then normalizes, like training.
- The installed `celldetective` command failed with `AttributeError`; only
  `python -m celldetective` worked. Package data is now located through
  `importlib.resources`.
- Closing a window while one of its loaders was still running could crash the
  software with an access violation: running threads are now kept alive and
  stopped cleanly on every teardown path.
- An error on one reference cell no longer discards every pair measurement of
  the position.
- The model parameter dialog refuses a negative cell size, and a non-positive
  target size saved by an earlier build is ignored with a warning instead of
  mirroring or failing the run.
- `Calibrate...` in the Table Explorer no longer takes the `Ctrl+C` shortcut,
  which made the cells of the table impossible to copy.
- The "Read the tutorial" links of the classification and experiment-structure
  helpers pointed to pages that do not exist.
- Cellpose models could not be loaded at all on Windows: the model name was
  derived from the model path with `split("/")[-2]`, which raises `IndexError`
  on an `os.sep`-joined path.
- A channel mapping that feeds the same experiment channel into several of a
  model's input slots no longer leaves all but the first slot black. Channel
  matching in `segment()` is also consistently case-insensitive now, instead of
  resolving indices case-insensitively but transferring pixels case-sensitively.
- Listing the segmentation models no longer deletes model directories or creates
  category directories as a side effect when it is only being asked what is
  available.
- `segment()` no longer crashes when the model cannot be located; it logs and
  returns None.
- Labels written into the napari viewer are refused rather than silently wrapped
  round when they do not fit the layer's integer type, which used to alias a new
  cell onto an existing one.
- Segmenting a frame from napari can be undone with `Ctrl+Z` like any other edit,
  and reports the number of objects rather than the highest label value.
- Declining napari's "are you sure you want to close?" prompt no longer takes the
  frame-segmentation panel down with it. The panel used to tear itself down as
  soon as the close was *attempted*, leaving a viewer that stayed open with a
  vanished, permanently inert panel.
- A model whose download was interrupted no longer shadows the copy on Zenodo
  forever. `locate_segmentation_model()` skips a local directory that has no
  `config_input.json`, so the next run re-downloads it instead of failing with
  "could not be loaded" every time.
- The frame-segmentation panel builds its channel and parameter rows after a
  model is fetched on its first run, instead of leaving the "not downloaded yet"
  placeholder up until the model dropdown is cycled.
- A cell size of zero is rejected with a message naming the field, rather than
  failing the run with `float division by zero`.
- `prepare_segmentation_model()` no longer raises `KeyError` on a Cellpose
  `config_input.json` that omits `diameter`, `cellprob_threshold` or
  `flow_threshold` when the caller passes those values explicitly.
- A cell size set in the model parameter dialog now reaches the full-position
  run for a generalist Cellpose model too. The pipeline read the trained size
  from a `cell_size_um` key those models do not carry, so the setting rescaled
  the napari preview and `segment()` while the run it was previewing ignored it.
  All three now go through `trained_cell_size_um()`.
- Closing the napari viewer during a segmentation run no longer strands the
  worker thread. Detaching the panel's slots cleared the whole `finished`
  signal, including the worker's own cleanup, so a run still in flight kept its
  thread, the image stack and the loaded network alive for the rest of the
  session.

### Documentation
- New guide to register stacks in the software; the Preprocessing page presents
  both in-software and Fiji registration.
- Guides updated for the configuration editor, the Table Explorer menus and
  tools, the reading of the statistical tables, the napari single-frame
  segmentation and annotation corrector, the help panels and sliding-window
  event detection.
- The annotated figures are now SVG files built from scripted captures of the
  software (`docs/figures`), so they can be rebuilt when the interface changes.

## [1.5.3] - 2026-06-04

This release focuses entirely on window sizing and multi-monitor / high-DPI
display handling. Previously, windows were sized against the *primary* screen
and locked with fixed sizes, which left dialogs and panels mis-sized,
off-screen, or with inaccessible buttons when the app was opened on a secondary
or scaled display.

### Added
- New `get_current_screen_geometry()` helper that returns the available
  geometry of the monitor where the cursor (or the window) actually is, rather
  than always using the primary screen.
- High-DPI support: enabled `AA_EnableHighDpiScaling` and `AA_UseHighDpiPixmaps`
  at startup, so the interface and icons scale correctly on high-DPI / 4K
  monitors.

### Changed
- All screen-size lookups now route through `get_current_screen_geometry()`
  across the app: init window, Control Panel, dynamic progress dialog, settings
  panels, pivot table view, and the new-experiment configuration dialog.
- The Control Panel's `screen_width` / `screen_height` are now live properties
  that re-evaluate against the current screen, so collapsing/expanding panels
  recomputes against the correct monitor.
- Windows no longer use `setFixedSize`. They now use sensible minimum sizes plus
  a resize to a fraction of the current screen, so they remain resizable and
  adapt to the active display.
- The Control Panel height is capped at 90% of the current screen, and the cap
  is re-applied dynamically when the process, preprocessing, and
  interactions/neighborhood blocks are collapsed/expanded — keeping action
  buttons reachable on small or scaled screens.
- Annotators and the threshold configuration wizard (`BaseAnnotator`,
  `PairEventAnnotator`, `ThresholdConfigWizard`) now use fixed minimum sizes
  (e.g. 800×600) and resize to 80% of the current screen instead of forcing an
  80%-of-primary-screen minimum.
- The new-experiment condition-labels dialog uses a fixed minimum width and
  resizes to a screen-relative width.
- The init window now uses `setMinimumSize(sizeHint())` instead of a fixed size,
  allowing it to grow when needed.

## [1.5.2] - 2026-05-03

This release adds several new cell measurements, rewrites the custom-measurement
API documentation, and includes a large robustness pass (the "Claude audit"):
silent failures were removed, `print` calls converted to proper logging,
`assert`s replaced with explicit exceptions, and numerous edge cases hardened.

### Added
- New shape measurements: `circularity` (4π·area / perimeter²) and
  `aspect_ratio` (major axis / minor axis), both produced as single scalar
  columns with no channel suffix.
- New per-channel intensity distribution moments: `intensity_skewness` and
  `intensity_kurtosis` (Fisher / excess).
- Mask contact-site intensity measurement and accompanying tests.
- Membrane-to-cytoplasm (M/C) intensity ratio measurement.
- Custom-measurement API now supports three signatures (shape-only,
  per-channel intensity, and single-`target_channel` intensity), documented in
  the "write a custom measurement" guide.
- New `regionprops` reference page in the documentation.
- New test suites: contact-site intensity and extra-properties (including the
  new measurement GUI).

### Changed
- Centralized `COLUMN_LABELS` and aligned feature definitions with the code.
- Converted `print` statements to structured logging and replaced `assert`s
  with explicit, descriptive exceptions across the codebase.
- Replaced `os.abort` with `sys.exit` for clean shutdown.
- btrack pinned to `>=0.5.13,<0.8`, and btrack logs are now surfaced to the
  user.

### Fixed
- Relative-measurements indexing bug, plus bugs in pair, intersection, and
  contact-site measurements.
- Center-of-mass displacement calculation.
- Neighborhood column detection.
- `StackVisualizer` threading regression and intertwined-animation bug when
  resizing the event-annotation window.
- Channel-index handling and a Windows access-violation error.
- Robustness safety nets: torch unavailable, empty channel list, imageio
  versions that mishandle array-type frame indices, and uninitialized
  variables.

## [1.5.1] - 2026-03-28

Adds a suite of interactive table-derived plots and binned-data visualization,
plus a round of bug fixes.

### Added
- **Histogram in the measurement annotator** for quick data inspection.
- **Binned data and binned plots** — group data into bins with dedicated plot
  support for visualizing binned distributions.
- **Parallel-coordinates plot** for multi-dimensional data exploration in the
  table UI.
- **Correlation plot** — correlation matrix for pairwise relationships between
  measurements.
- **Interactive plots from the table** — table-derived plots are now
  interactive, and statistical results (p-values, effect sizes) can be
  exported.
- **Visual selector for plots** with improved colormap behavior.
- **More intuitive 2D plotting** — improved histogram and KDE interactions in
  the table UI.
- Settings windows now enforce a minimum width to prevent layout issues on
  small screens.

### Fixed
- Empty-dataframe crash when no cells are detected on a given frame.
- Styling inconsistencies in the correlation-matrix and parallel-coordinates
  windows.
- Empty-table bug when opening neighborhood settings ([#21]).
- Cellpose model-parameter dialog bug ([#22]).
- Measurement bug ([#23]).
- Empty-table handling, via a shared helper function deployed across all
  relevant widgets.
- Crash when opening the pair annotator on untracked data.
- Diameter type-coercion bug (int/float).
- Classifier-widget behavior.
- Tracking bug.
- Linux floating-point precision bug.
- `groupby` bug on track collapse.
- Progress-bar time estimation for reversed-frame segmentation.

### Documentation
- Switched to a card-based documentation portal.
- Renamed the "Pair Event Annotator" to **Interaction Annotator** and the
  "Static Measurements Annotator" to **Phenotype Annotator**.
- Documented the multi-threshold segmentation pipeline and the OR operation
  for mask union.

## [1.5.0] - 2026-02-12

A major feature release: progress feedback throughout the pipeline, optional
heavy dependencies, faster startup, a reorganized processing UI, and a large
documentation and test overhaul.

### Added
- **Progress bars across the pipeline:** neighborhood computation, background
  correction and preprocessing, tracking, and downloads (demos / models /
  datasets), plus a generic download progress window and an advanced
  stack-loader bar.
- **Live training feedback:** training loss and plots shown directly in the
  progress popup.
- **Viewer improvements:** framerate slider, next/previous-frame buttons,
  interactive time-series integration in the event viewer, and an improved spot
  detection viewer.
- Edit the config file directly from within Celldetective.
- Non-blocking napari with a load progress dialog for annotation correction,
  and stylized napari buttons.
- Freeze U-Net layers for more efficient transfer learning; model-fit preview
  on a single image.
- Recent-projects list capped at the last 10.

### Changed
- **Optional heavy dependencies:** TensorFlow, StarDist, and Cellpose are now
  optional, with graceful fallbacks and partial-install support; clearer
  messages when StarDist/torch are missing.
- **Faster startup** via lazy TensorFlow imports and lightened startup-window
  imports.
- Split the monolithic `process_block` into separate `interactions_block`,
  `preprocessing_block`, and `process_block` panels.
- Major refactor of the measure annotator and edge/stack visualizers; renamed
  the Cellpose/StarDist submodules to reduce confusion.
- Migrated `|` type hints to `Union` and added function typing throughout, with
  auto-generated typing from docstrings in the docs.

### Fixed
- Interactions-table and contour-viewer (incl. local correction) bugs.
- Spot-detection measurement bugs and channel-offset viewer bugs.
- GPU selected while torch is not configured for it.
- Tracking: interpolate time gaps, group-by tracks, and progress when masks are
  missing/empty.
- Circular-import issues with napari and TableUI.
- Keras-version MSE bug and a Windows-specific pretrained-event-model bug;
  Zenodo download path issue.

### Tests / CI
- Large expansion of the GUI and unit test suites (table UI, thresholds,
  survival UI, viewers, segmentation model loader, settings panels, partial
  install, image formats, and more).
- Resolved Windows access-violation, hanging, and stalling test issues; build
  the package on tag and fix the PyPI workflow.

[1.6.5]: https://github.com/celldetective/celldetective/compare/v1.6.4...v1.6.5
[1.6.4]: https://github.com/celldetective/celldetective/compare/v1.6.3...v1.6.4
[1.6.3]: https://github.com/celldetective/celldetective/compare/v1.6.2...v1.6.3
[1.6.2]: https://github.com/celldetective/celldetective/compare/v1.6.1...v1.6.2
[1.6.1]: https://github.com/celldetective/celldetective/compare/v1.6.0...v1.6.1
[1.6.0]: https://github.com/celldetective/celldetective/compare/v1.5.3...v1.6.0
[1.5.3]: https://github.com/celldetective/celldetective/compare/v1.5.2...v1.5.3
[1.5.2]: https://github.com/celldetective/celldetective/compare/v1.5.1...v1.5.2
[1.5.1]: https://github.com/celldetective/celldetective/compare/v1.5.0...v1.5.1
[1.5.0]: https://github.com/celldetective/celldetective/compare/v1.4.3...v1.5.0
[#21]: https://github.com/celldetective/celldetective/issues/21
[#22]: https://github.com/celldetective/celldetective/issues/22
[#23]: https://github.com/celldetective/celldetective/issues/23
