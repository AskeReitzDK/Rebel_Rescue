# Rebel Rescue: Initial Reflection

## The problem as I understand it

For each rebel and each time from 1 to 1000, estimate the rebel's 3D position using only the public broadcast stream. Each output row contains a time, rebel name, estimated x/y/z coordinates, and an uncertainty value. Rows may be omitted when there is not enough evidence.

The central structure is that rebels remain on the same ship, and everyone on a ship shares its movement. This makes the task more than independent location estimation: clues about one passenger or one ship can help locate all its passengers.




## What the repository provides

- Ten labeled worlds (`0001` through `0010`), each with a public-message file and a truth file. The truth logs contain star locations, ship movements, rebel-to-ship assignments, and the locations and types of emitted messages.
- One unlabeled public stream, `assignment_public.txt`, with 1,238 broadcasts.
- Public training streams contain 1,343 to 1,916 broadcasts each. Their truth logs describe 29 to 36 rebels and 3,000 to 6,000 ship-movement rows.
- The three message types are `LOC` (an approximate coordinate), `NEA` (the nearest star's identifier), and `COT` (a co-traveller's name).
- The notebooks are exploratory helpers: `truth_plotter` visualizes labeled worlds, `public_plotter` parses and plots public messages, and `grade_assignment` calls the grading utility. Their cells are not marked as run in the current session, though some saved outputs are present.
- `sample_answer.txt` demonstrates the required row format using the true positions from a labeled world. It is not a prediction strategy for the hidden assignment.

## Initial hypotheses

1. Ship paths contain useful regularity. The brief explicitly says travel is not completely random, and the labeled paths should reveal whether ships move between stars, clusters, or repeated route patterns.
2. `NEA` messages constrain a rebel to the region where the named star is nearest; the exact star coordinates are available in the labeled worlds and can be inferred from the assignment data only if that information is also supplied there. This is a regional clue, not a direct position fix.
3. `COT` messages can reveal ship membership. Since passengers do not change ships, a connected set of co-traveller references may let one rebel's location evidence inform the rest of the group.
4. The usefulness and error scale of `LOC`, and the leak rate by time or position, need to be measured empirically rather than assumed.

## What the score implies

The grader evaluates each submitted position with a 3D Gaussian density centered at the estimate, using the submitted uncertainty as the same standard deviation on all three axes. Accurate estimates can support a smaller uncertainty; an overly confident miss is costly. The practical target is therefore a calibrated position and uncertainty, not just a plausible trajectory. The helper also accepts missing rows, so coverage and confidence should be considered together.

## Questions to resolve next

- What movement patterns generalize across the ten labeled worlds, and how should a holdout world be used to test that?
- How noisy are the `LOC` coordinates, and does that noise vary with time or location?
- How often do `NEA` and `COT` occur, and can their timing patterns be learned from the labeled streams?
- How much can `COT` links establish complete passenger groups when some rebels never broadcast?
- Which combination of direct observations, route structure, and group membership gives the best held-out score at each time?

## First analysis plan

1. Treat `python/` as provided sample material: read it for format and behavior, but do not execute or modify its files. Write any needed parser or analysis code in `solution/` and use the provided data files as read-only inputs.
2. Measure message coverage and compare each public clue to its corresponding truth position; quantify `LOC` error and the geometric constraint from `NEA`.
3. Build a simple baseline from the strongest direct clues, then evaluate it on held-out worlds before adding route or ship-group inference.
4. Track both score and coverage, and calibrate uncertainty from held-out errors rather than choosing it by intuition.

This is a starting notebook in prose, not a claim that the hypotheses have been verified. Record each experiment, its held-out result, and any change in understanding below as the work continues. Keep implementation and generated deliverables in `solution/`, and reasoning and experiment notes in `reflection/`.