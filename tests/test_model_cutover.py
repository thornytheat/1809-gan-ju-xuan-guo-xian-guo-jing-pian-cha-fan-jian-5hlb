import csv
import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from citralign.model_cutover.contracts import grading_AreaComparison
from citralign.model_cutover.service import (grading_cutover_training, grading_decision,
                                             grading_within_area)
from citralign.profile import grading_AREA_NAMES
from citralign.workflow import Session

grading_TZ = timezone.utc
grading_OPENED = datetime(2025, 1, 1, tzinfo=grading_TZ)
grading_FIT_END = datetime(2025, 3, 1, tzinfo=grading_TZ)
grading_CAL_END = datetime(2025, 5, 1, tzinfo=grading_TZ)
grading_SCORED = datetime(2025, 7, 1, tzinfo=grading_TZ)
grading_HEADER = ('reference', 'area', 'happened', 'received', 'revision', 'resolved', 'outcome',
                  'censored', 'diameter', 'roller_gap', 'feed_rate', 'speed_gap')


def grading_outcome(readings, changed):
    grading_diameter, _, grading_feed, grading_speed = readings
    grading_base = 18 + .9 * grading_diameter + .35 * grading_feed
    # The new process reacts to speed_gap; the old one ignores it.
    return grading_base + (1.8 * (grading_speed - 9) if changed else 0.)


def grading_readings(rng, low_speed=False):
    return (rng.uniform(3, 13), rng.uniform(6, 30), rng.uniform(8, 42),
            rng.uniform(8, 18) if low_speed else rng.uniform(0, 18))


def grading_build_export(destination, seed=23, live=12):
    rng = random.Random(seed)
    rows = []
    counter = 0

    def emit(happened, changed, readings, received=None, resolved=None, matured=True):
        nonlocal counter
        counter += 1
        reference = f'CUT-{counter:04d}'
        received = happened + timedelta(minutes=10) if received is None else received
        if matured:
            resolved = happened + timedelta(hours=6) if resolved is None else resolved
            value = grading_outcome(readings, changed) + rng.gauss(0, 1.2)
        else:
            resolved, value = None, None
        return [reference, area, happened.isoformat(), received.isoformat(), '1',
                resolved.isoformat() if resolved else '', '' if value is None else f'{value:.5f}',
                '0', *(f'{reading:.5f}' for reading in readings)]

    windows = ((grading_OPENED, grading_FIT_END, timedelta(hours=2), False),
               (grading_FIT_END, grading_CAL_END, timedelta(hours=8), True),
               (grading_CAL_END, grading_SCORED, timedelta(hours=6), True))
    for start, end, step, changed in windows:
        moment = start
        while moment < end:
            for area in grading_AREA_NAMES:
                rows.append(emit(moment, changed, grading_readings(rng)))
                moment += step
    # A matured row delivered after the cutoff must not join this training round.
    rows.append(emit(grading_CAL_END - timedelta(days=4), True, grading_readings(rng),
                     received=grading_CAL_END + timedelta(hours=2)))
    # A row whose label matures after the cutoff is deferred as well.
    rows.append(emit(grading_CAL_END - timedelta(days=3), True, grading_readings(rng),
                     resolved=grading_CAL_END + timedelta(hours=20)))
    for area in grading_AREA_NAMES:
        for position in range(live):
            # Pending rows: already happened before scoring, no outcome yet.
            rows.append(emit(grading_SCORED - timedelta(hours=6) + timedelta(minutes=position), True,
                             grading_readings(rng, low_speed=True), matured=False))
    with Path(destination).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(grading_HEADER)
        writer.writerows(rows)


@pytest.fixture(scope='module')
def changed(tmp_path_factory):
    folder = tmp_path_factory.mktemp('cutover')
    source, clock = folder / 'export.csv', folder / 'clock.json'
    grading_build_export(source)
    clock.write_text(json.dumps({'opened': grading_OPENED.isoformat(), 'fit_end': grading_FIT_END.isoformat(),
                                 'calibration_end': grading_CAL_END.isoformat(), 'scored': grading_SCORED.isoformat(),
                                 'embargo_hours': 8}), encoding='utf-8')
    return Session(source, clock)


def test_sample_keeps_version_when_a_measured_area_regresses(session):
    # The sample's middle area is marginally worse under the challenger, so the
    # rule "any measured area gets worse means keep" must hold the old version.
    assert session.cutover.state == 'KEEP'
    assert not session.cutover.switched
    assert any(area.difference > 0 for area in session.cutover.areas)
    assert session.evidence()['scoring']['role'] == 'champion'
    assert any(reason.startswith('HOLDOUT_REGRESSION:') for reason in session.cutover.reasons)


def test_global_alarm_alone_does_not_train_a_new_version(session):
    within, triggers = grading_within_area(session.shift, session.training, tuple(session.live_signals.values()))
    # Every triggered area must be comparable; composition alone cannot trigger.
    assert all(block['comparable'] for block in within if block['alerts'])
    assert set(triggers) == {block['area'] for block in within if block['alerts']}
    # With no within-area trigger the decision never builds a challenger.
    state, reasons = grading_decision(True, (), (), ())
    assert state == 'COMPOSITION_ONLY' and reasons == ('GLOBAL_MIX_ONLY',)
    state, reasons = grading_decision(False, (), (), ())
    assert state == 'STABLE' and reasons == ('NO_WITHIN_AREA_CHANGE',)


def test_within_area_alert_ignores_unpaired_and_low_count_areas(session):
    within, triggers = grading_within_area(session.shift, session.training, ())
    assert triggers == ()
    assert all(block['state'] == 'NO_PAIR' and not block['comparable'] for block in within)


def test_cutoff_training_defers_late_and_immature_labels(changed):
    training, deferred, cutoff = grading_cutover_training(changed.source.rows, changed.clock)
    assert cutoff == changed.clock.calibration_end
    assert all(row.resolved is not None and row.resolved <= cutoff for row in training)
    assert all(row.received <= cutoff for row in training)
    reasons = {item['reason'] for item in deferred}
    assert {'LATE_DELIVERY', 'LABEL_NOT_MATURE'} <= reasons
    # Deferred rows stay out of the training snapshot but remain queryable.
    held = {row.reference for row in training}
    assert all(item['reference'] not in held for item in deferred)
    # A late delivery already in training must not be reported twice.
    assert len({(item['reference'], item['revision']) for item in deferred}) == len(deferred)
    assert changed.cutover.training_count == len(training)
    assert changed.cutover.late_excluded == len(deferred)


def test_changed_process_switches_to_challenger(changed):
    assert changed.shift.level in ('WATCH_SHIFT', 'HIGH_OOD')
    assert changed.cutover.state == 'SWITCH', changed.cutover.reasons
    assert changed.cutover.switched
    assert changed.evidence()['scoring']['role'] == 'challenger'
    assert changed.scoring_model.parameters['fit_sha256'] != changed.model.parameters['fit_sha256']
    assert all(area.difference < 0 for area in changed.cutover.areas)


def test_trial_uses_new_model_only_after_cutover(changed):
    assert changed.evidence()['scoring']['fit_sha256'] == changed.cutover.challenger.public()['fit_sha256']
    champion = changed.cutover.champion.public()['fit_sha256']
    assert changed.evidence()['model']['parameters']['fit_sha256'] == champion
    assert changed.cutover.challenger.training_count > changed.cutover.champion.training_count


def test_record_probes_follow_the_scoring_model(changed):
    from citralign.size_profile.service import grading_perturbation_paths

    reference = changed.replay.live[0].reference
    detail = changed.explain(reference)
    paths = grading_perturbation_paths(changed.by_reference[reference], changed.scoring_geometry)
    expected = changed.scoring_model.predict(paths[0]['upper_input'])
    assert detail['measurement_bounds'][0]['forecast_at_high'] == pytest.approx(expected, abs=1e-8)
    assert detail['measurement_bounds'][0]['field'] == paths[0]['field']
    # Attribution is produced by the scoring model, so it must match that model's probes.
    signal = changed.live_signals[reference]
    probe = list(signal.number)
    probe[0] += .04
    shift = changed.scoring_model.predict(probe) - changed.scoring_model.predict(signal.number)
    assert detail['importance'][0]['difference'] == pytest.approx(shift, abs=1e-8)


def test_switch_failure_keeps_old_version(changed, monkeypatch):
    import citralign.workflow as workflow

    original = workflow.Session._score_live

    def broken(self, model, calibration, geometry, training):
        if model is self.cutover.challenger_model:
            raise ValueError('模拟切换失败')
        return original(self, model, calibration, geometry, training)

    monkeypatch.setattr(workflow.Session, '_score_live', broken)
    # Rebuild the same scenarios with the injected failure in place.
    session = Session(changed.source_path, changed.clock_path)
    assert session.cutover.state == 'FAILED'
    assert session.cutover.reasons[-1] == 'SWITCH_FAILED'
    assert session.cutover_fallback == '模拟切换失败'
    assert session.evidence()['scoring']['role'] == 'champion'
    assert session.scoring_model is session.model
    assert len(session.candidates) == len(session.replay.live)


def test_holdout_comparison_is_paired_per_area():
    areas = (
        grading_AreaComparison('小果工位', 14, 2.0, 1.0),
        grading_AreaComparison('中果工位', 14, 1.0, 1.0),
    )
    assert [area.regressed for area in areas] == [False, False]
    state, _ = grading_decision(True, ('小果工位',), areas, ())
    assert state == 'SWITCH'
    regressed = (grading_AreaComparison('小果工位', 14, 1.0, 1.5),)
    state, reasons = grading_decision(True, ('小果工位',), regressed, ())
    assert state == 'KEEP' and reasons == ('HOLDOUT_REGRESSION:小果工位',)


def test_unmeasured_area_defers_decision():
    state, reasons = grading_decision(True, ('小果工位',), (), ('小果工位',))
    assert state == 'DEFERRED'
    assert reasons == ('NO_HOLDOUT_MEASUREMENTS', 'UNMEASURED:小果工位')


def test_switch_names_unmeasured_areas(changed):
    state, reasons = grading_decision(True, ('小果工位',),
                                      (grading_AreaComparison('小果工位', 9, 2., 1.),),
                                      ('大果工位',))
    assert state == 'SWITCH'
    assert 'UNMEASURED:大果工位' in reasons


def test_api_exposes_cutover_evidence(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    from citralign.api import app

    monkeypatch.setenv('DECISION_LOG', str(tmp_path / 'decisions.db'))
    client = TestClient(app)
    document = client.get('/api/plan').json()['report']
    cutover = client.get('/api/cutover').json()
    assert cutover == document['evidence']['cutover']
    assert cutover['state'] in cutoverLabels()
    assert document['evidence']['scoring']['role'] in ('champion', 'challenger')


def cutoverLabels():
    return {'STABLE', 'COMPOSITION_ONLY', 'KEEP', 'SWITCH', 'DEFERRED', 'FAILED'}
