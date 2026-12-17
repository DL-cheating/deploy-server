"""Associate observations with people and confirm changes in their glasses state."""

from dataclasses import dataclass
from math import isfinite

import numpy as np
from scipy.optimize import linear_sum_assignment

from glasses_transitions import GlassesChange, GlassesState
from group_faces import contains, face_center, overlaps_face, upper_region
from wrist_motion import MAX_PEOPLE, PeopleTracker


@dataclass(frozen=True)
class Observation:
    anchor: tuple
    box: tuple
    wearing_score: float | None


@dataclass(frozen=True)
class GlassesView:
    person: int
    box: tuple | None
    state: int | None
    observed: bool
    checking: bool
    put_on: GlassesChange | None
    took_off: GlassesChange | None


def match_faces(people, faces, frame_size):
    if not len(people) or not faces:
        return {}
    invalid = 100.
    cost = np.full((len(people), len(faces)), invalid)
    for i, person in enumerate(people):
        region = upper_region(person, frame_size)
        left, top, right, bottom = region
        width, height = right - left, bottom - top
        for j, face in enumerate(faces):
            if contains(region, face):
                x, y = face_center(face)
                cost[i, j] = abs(x - (left + right) / 2) / width + abs(y - top - .36 * height) / height
    rows, cols = linear_sum_assignment(cost)
    return {i: j for i, j in zip(rows, cols) if cost[i, j] < invalid}


def collect_observations(frame, predictor, person_detector, fallback=None):
    """Use the primary face crop when both detectors see the same person."""
    height, width = frame.shape[:2]
    people = person_detector.boxes(frame)
    faces = list(predictor.detect_faces(frame))
    primary = match_faces(people, faces, (height, width))
    assigned = {i: faces[j] for i, j in primary.items()}
    paired = set(primary.values())
    unassigned = [face for j, face in enumerate(faces) if j not in paired]

    if fallback is not None and len(faces) < MAX_PEOPLE:
        extra = [box for box in fallback.detect_faces(frame)
                 if not any(overlaps_face(box, previous) for previous in faces)]
        recovered = match_faces(people, extra, (height, width))
        for i, j in recovered.items():
            if i not in assigned:
                assigned[i] = extra[j]
        matched_extra = set(recovered.values())
        unassigned.extend(box for j, box in enumerate(extra) if j not in matched_extra)

    observations = [
        Observation(tuple(people[i]), box, predictor.predict_face(frame, box)[1])
        for i, box in assigned.items()
    ]
    for box in unassigned[:MAX_PEOPLE - len(observations)]:
        left, top, right, bottom = box
        w, h = right - left, bottom - top
        anchor = (max(0, left - w / 2), max(0, top - h / 3),
                  min(width, right + w / 2), min(height, bottom + 1.2 * h))
        observations.append(Observation(anchor, box, predictor.predict_face(frame, box)[1]))
    missing = (Observation(tuple(person), tuple(person), None)
               for i, person in enumerate(people) if i not in assigned)
    for item in missing:
        if len(observations) == MAX_PEOPLE:
            break
        observations.append(item)
    return observations


class GlassesTracker:
    def __init__(self):
        self.people = PeopleTracker(track_timeout=3.5)
        self.states = {}
        self.changes = {}
        self.last_sample = -1

    def update(self, observations, timestamp):
        if timestamp <= self.last_sample:
            raise ValueError("Glasses samples must use increasing timestamps.")
        self.last_sample = timestamp
        ids = self.people.track_boxes(np.asarray([item.anchor for item in observations]), timestamp)
        current = dict(zip(ids, observations))
        self.states = {i: state for i, state in self.states.items() if i in self.people.tracks}
        self.changes = {i: changes for i, changes in self.changes.items() if i in self.people.tracks}
        views, events = [], []
        for ident in sorted(self.people.tracks):
            observation = current.get(ident)
            score = observation.wearing_score if observation is not None else None
            observed = score is not None and isfinite(score)
            if ident not in self.states:
                self.states[ident] = GlassesState()
                self.changes[ident] = {}
            state = self.states[ident]
            if state.state is None and observed and (score <= state.removal_max_score or score >= .60):
                # A clear first observation establishes the baseline without generating an event.
                state = self.states[ident] = GlassesState(initial_state=int(score >= .50))
            evidence = score
            if state.state == 1 and observed and score <= state.removal_max_score:
                left, top, right, bottom = observation.box
                if bottom - top < .75 * (right - left):
                    # A heavily foreshortened face does not establish that the glasses came off.
                    evidence = None
            change = state.update(timestamp, evidence)
            if change is not None:
                self.changes[ident][change.current] = change
                events.append((ident, change))
            checking = observed and int(score >= .50) != state.state
            views.append(GlassesView(
                ident, observation.box if observation is not None else None, state.state,
                observed, checking, self.changes[ident].get(1), self.changes[ident].get(0),
            ))
        visible = [view for view in views if view.box is not None]
        missing = [view for view in views if view.box is None]
        views = visible + missing[:MAX_PEOPLE - len(visible)]
        return sorted(views, key=lambda view: view.person), events
