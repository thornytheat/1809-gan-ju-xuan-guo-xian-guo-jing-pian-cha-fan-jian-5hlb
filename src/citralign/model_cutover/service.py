from collections import defaultdict
from datetime import timedelta
from statistics import mean

from ..fruit_knn.service import grading_fit, grading_paired
from ..harvest_shift.service import grading_conditional_population
from ..orchards_at_cut.timeline import grading_visible_versions
from ..packline_score.service import grading_calibrate
from ..profile import grading_AREA_NAMES, grading_CLASSIFICATION
from ..size_profile.service import grading_learn_geometry, grading_signal_row
from .contracts import grading_AreaComparison, grading_Cutover, grading_ModelVersion

grading_WITHIN_AREA_THRESHOLD = .25
grading_TOLERANCE = 1e-6
grading_CROSS_FIT_FOLDS = 5
grading_ALARM_LEVELS = ('WATCH_SHIFT', 'HIGH_OOD')


def grading_cutover_training(records, clock):
    """Freeze the challenger's training rows at the calibration cutoff.

    Anything whose outcome or delivery lands after the cutoff is not part of this
    training round; it is reported as deferred so a later round can pick it up.
    """
    cutoff = clock.calibration_end
    gap = timedelta(hours=clock.embargo_hours)
    opened = clock.opened
    visible = grading_visible_versions(records, cutoff)
    training = [row for row in visible
                if opened <= row.happened < cutoff - gap
                and row.resolved is not None and row.resolved <= cutoff
                and row.outcome is not None and not row.censored]
    training.sort(key=lambda row: (row.happened, row.reference))
    held = {(row.reference, row.revision) for row in training}
    deferred = {}
    for row in visible:
        if not opened <= row.happened < cutoff:
            continue
        if (row.reference, row.revision) in held:
            continue
        if row.censored:
            reason = 'CENSORED'
        elif row.happened >= cutoff - gap:
            reason = 'EMBARGO'
        elif row.resolved is None or row.resolved > cutoff:
            reason = 'LABEL_NOT_MATURE'
        else:
            reason = 'UNAVAILABLE'
        deferred[(row.reference, row.revision)] = {
            'reference': row.reference, 'revision': row.revision, 'area': row.area,
            'reason': reason, 'received': row.received.isoformat(),
            'resolved': row.resolved.isoformat() if row.resolved else None}
    for row in records:
        if not opened <= row.happened < cutoff or row.received <= cutoff:
            continue
        if (row.reference, row.revision) in held:
            continue
        deferred[(row.reference, row.revision)] = {
            'reference': row.reference, 'revision': row.revision, 'area': row.area,
            'reason': 'LATE_DELIVERY', 'received': row.received.isoformat(),
            'resolved': row.resolved.isoformat() if row.resolved else None}
    ordered = tuple(deferred[key] for key in sorted(deferred, key=lambda key: (deferred[key]['received'], key)))
    return tuple(training), ordered, cutoff


def grading_within_area(report, reference, live, threshold=grading_WITHIN_AREA_THRESHOLD):
    """Compare live rows to training inside each work area.

    A global PSI alarm can come from a change of work-area mix while every area
    keeps its own process. Only comparable, within-area movement counts as a
    reason to consider a new model version.
    """
    if threshold <= 0:
        raise ValueError('工位内漂移线须为正有限值')
    blocks = grading_conditional_population(report, reference, live)
    evidence = []
    triggers = []
    for block in blocks:
        comparable = block['state'] == 'COMPARABLE'
        alerts = tuple(variable for variable in block['variables']
                       if comparable and variable['conditional_psi'] >= threshold)
        if alerts:
            triggers.append(block['area'])
        evidence.append({**block, 'comparable': comparable,
                         'alerts': [{'feature': variable['feature'],
                                     'conditional_psi': variable['conditional_psi'],
                                     'excess': variable['excess']} for variable in alerts[:3]]})
    return tuple(evidence), tuple(triggers)


def grading_cross_fit(rows, classification, folds=grading_CROSS_FIT_FOLDS):
    """Train the challenger and estimate its calibration out of sample.

    Calibrating on the rows the challenger was fitted on would understate its
    residual width and make the holdout comparison unfair. Time-ordered folds
    keep the calibration honest while still using every matured row.
    """
    ordered = tuple(sorted(rows, key=lambda row: (row.happened, row.reference)))
    if len(ordered) < 12:
        raise ValueError('换版训练至少需要 12 条已成熟单据')
    ordered = tuple(grading_signal_row(row) for row in ordered)
    split = min(folds, max(2, len(ordered) // 12))
    pairs = []
    for fold in range(split):
        holdout = [row for position, row in enumerate(ordered) if position * split // len(ordered) == fold]
        retained = [row for position, row in enumerate(ordered) if position * split // len(ordered) != fold]
        if len(retained) < 12:
            raise ValueError('换版交叉校准的留出折过小')
        grading_pairs = grading_paired(grading_fit(retained), holdout)
        pairs.extend(pair for pair in grading_pairs if pair[1].target is not None and not pair[1].censored)
    model = grading_fit(ordered)
    calibration = grading_calibrate(pairs, classification)
    return model, calibration, 'CROSS_FIT'

def grading_area_error(model, calibration, rows, classification):
    buckets = defaultdict(list)
    for estimate, row in grading_paired(model, rows):
        if row.target is None or row.censored:
            continue
        adjusted = calibration.apply(estimate)
        buckets[row.area].append((adjusted - row.target) ** 2 if classification else abs(adjusted - row.target))
    return {area: (len(errors), mean(errors)) for area, errors in buckets.items()}


def grading_compare_holdout(champion, champion_calibration, challenger, challenger_calibration,
                            rows, classification):
    left = grading_area_error(champion, champion_calibration, rows, classification)
    right = grading_area_error(challenger, challenger_calibration, rows, classification)
    areas = tuple(grading_AreaComparison(area, left[area][0], left[area][1], right[area][1])
                  for area in sorted(set(left) & set(right)))
    unmeasured = tuple(area for area in grading_AREA_NAMES if area not in left)
    return areas, unmeasured


def grading_decision(global_alarm, triggers, areas, unmeasured, tolerance=grading_TOLERANCE):
    if not triggers:
        if global_alarm:
            return 'COMPOSITION_ONLY', ('GLOBAL_MIX_ONLY',)
        return 'STABLE', ('NO_WITHIN_AREA_CHANGE',)
    measured = tuple(area for area in areas if area.measured > 0)
    if not measured:
        return 'DEFERRED', ('NO_HOLDOUT_MEASUREMENTS',) + tuple(f'UNMEASURED:{area}' for area in unmeasured)
    regressed = tuple(area for area in measured if area.difference > tolerance)
    if regressed:
        return 'KEEP', tuple(f'HOLDOUT_REGRESSION:{area.area}' for area in regressed)
    improved = tuple(area for area in measured if area.difference < -tolerance)
    if improved:
        # Jobs without holdout rows cannot be judged; name them so the gap is visible.
        return 'SWITCH', tuple(f'HOLDOUT_IMPROVEMENT:{area.area}' for area in improved) + \
            tuple(f'UNMEASURED:{area}' for area in unmeasured)
    return 'KEEP', ('NO_HOLDOUT_IMPROVEMENT',) + tuple(f'UNMEASURED:{area}' for area in unmeasured)


def grading_evaluate_cutover(*, champion, champion_calibration, report, reference, live,
                             training, holdout, cutoff, deferred,
                             classification=grading_CLASSIFICATION,
                             threshold=grading_WITHIN_AREA_THRESHOLD,
                             tolerance=grading_TOLERANCE):
    within, triggers = grading_within_area(report, reference, live, threshold)
    global_alarm = report.level in grading_ALARM_LEVELS
    champion_version = grading_ModelVersion('champion', champion.name, champion.training_count,
                                            champion.parameters.get('fit_sha256', ''), champion_calibration)
    common = {'global_level': report.level, 'global_alarm': global_alarm,
              'trigger_areas': triggers, 'within_area': within,
              'training_cutoff': cutoff.isoformat(), 'training_count': len(training),
              'late_excluded': len(deferred), 'deferred': deferred,
              'champion': champion_version}
    if not triggers:
        state, reasons = grading_decision(global_alarm, triggers, (), ())
        return grading_Cutover(state, reasons, challenger=None, areas=(), unmeasured=(),
                               challenger_model=None, challenger_calibration=None,
                               challenger_geometry=None, **common)
    try:
        challenger, challenger_calibration, mode = grading_cross_fit(training, classification)
    except (ValueError, FloatingPointError) as error:
        return grading_Cutover('FAILED', ('CHALLENGER_FIT_ERROR',), challenger=None, areas=(), unmeasured=(),
                               error=str(error), challenger_model=None, challenger_calibration=None,
                               challenger_geometry=None, **common)
    challenger_version = grading_ModelVersion('challenger', challenger.name, challenger.training_count,
                                              challenger.parameters.get('fit_sha256', ''), challenger_calibration)
    try:
        challenger_geometry = grading_learn_geometry([grading_signal_row(row) for row in training])
    except ValueError as error:
        return grading_Cutover('FAILED', ('CHALLENGER_GEOMETRY_ERROR',), challenger=challenger_version,
                               areas=(), unmeasured=(), error=str(error),
                               challenger_model=challenger, challenger_calibration=challenger_calibration,
                               challenger_geometry=None, **common)
    areas, unmeasured = grading_compare_holdout(champion, champion_calibration, challenger,
                                                challenger_calibration, holdout, classification)
    state, reasons = grading_decision(global_alarm, triggers, areas, unmeasured, tolerance)
    reasons = reasons + (f'CALIBRATION:{mode}',)
    return grading_Cutover(state, reasons, challenger=challenger_version, areas=areas,
                           unmeasured=unmeasured, challenger_model=challenger,
                           challenger_calibration=challenger_calibration,
                           challenger_geometry=challenger_geometry, **common)
