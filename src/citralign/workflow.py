from dataclasses import asdict,replace
from datetime import datetime
from pathlib import Path
import json
from .profile import grading_CLASSIFICATION, grading_BASE_CAPACITY
from .grading_card.service import grading_reconcile_delivery
from .orchards_at_cut.contracts import grading_Clock
from .orchards_at_cut.service import grading_for_decision, grading_revision_chain, grading_embargo_audit, grading_clock_diagnostics, grading_cutoff_comparison
from .size_profile.service import grading_learn_geometry, grading_signal_row, grading_support_check, grading_perturbation_paths, grading_feature_quality, grading_summarize_feature_flags
from .fruit_knn.service import grading_fit, grading_paired, grading_local_sensitivity, grading_measurement_uncertainty, grading_grouped_fit_effects, grading_attribution_breakdown, grading_scored_revisions, grading_low_high_accounts
from .packline_score.service import grading_calibrate, grading_evaluate, grading_benchmark, grading_audit_residuals, grading_reliability_points, grading_choose_operating_threshold
from .harvest_shift.service import grading_watch, grading_conditional_population, grading_isolate_mix, grading_paired_historical_reasons, grading_observable_shift_alerts
from .size_repick.service import grading_build_plan, grading_judge, grading_affected, grading_reserve_sensitivity, grading_availability_impact
from .grade_docket.service import grading_fingerprint
from .model_cutover.service import grading_cutover_training, grading_evaluate_cutover

grading_DATA = Path(__file__).resolve().parents[2]/'sample_data'
grading_DEFAULT_INPUT = grading_DATA/'citralign-business-export.csv'
grading_DEFAULT_CLOCK = grading_DATA/'decision-window.json'


class Session:
    def __init__(self, source=grading_DEFAULT_INPUT, specification=grading_DEFAULT_CLOCK):
        payload = Path(source).read_bytes()
        self.source_path = source
        self.clock_path = specification
        raw_clock = json.loads(Path(specification).read_text(encoding='utf-8'))
        self.clock = grading_Clock(*(datetime.fromisoformat(raw_clock[key]) for key in
                             ('opened','fit_end','calibration_end','scored')), raw_clock['embargo_hours'])
        self.source = grading_reconcile_delivery(payload)
        self.replay = grading_for_decision(self.source.rows,self.clock)
        grading_training = tuple(grading_signal_row(row) for row in self.replay.fit.booked)
        cal_rows = tuple(grading_signal_row(row) for row in self.replay.calibration.booked)
        audit_rows = tuple(grading_signal_row(row) for row in self.replay.audit.booked)
        self.training = grading_training
        self.audit = audit_rows
        self.calibration_rows = cal_rows
        self.by_reference = {row.reference:row for row in self.replay.live}
        self.live_signals = {row.reference:grading_signal_row(row) for row in self.replay.live}
        self.geometry = grading_learn_geometry(grading_training)
        self.model = grading_fit(grading_training)
        self.calibration = grading_calibrate(grading_paired(self.model,cal_rows),grading_CLASSIFICATION)
        baseline = grading_benchmark([row.target for row in grading_training if not row.censored],grading_CLASSIFICATION)
        self.validation = grading_evaluate(grading_paired(self.model,audit_rows),self.calibration,baseline,grading_CLASSIFICATION)
        self.shift = grading_watch(grading_training,tuple(self.live_signals.values()),self.geometry)
        cutover_training, cutover_deferred, cutover_cutoff = grading_cutover_training(self.source.rows,self.clock)
        self.cutover = grading_evaluate_cutover(champion=self.model,champion_calibration=self.calibration,
                                                report=self.shift,reference=grading_training,
                                                live=tuple(self.live_signals.values()),
                                                training=cutover_training,holdout=audit_rows,
                                                cutoff=cutover_cutoff,deferred=cutover_deferred,
                                                classification=grading_CLASSIFICATION)
        # 试算随换版采用新模型及其校准；未换版或切换失败时保留旧版。
        self.cutover_fallback = None
        self.scoring_model = self.model
        self.scoring_calibration = self.calibration
        self.scoring_geometry = self.geometry
        grading_scoring = None
        if self.cutover.switched:
            try:
                grading_scoring = self._score_live(self.cutover.challenger_model,
                                                   self.cutover.challenger_calibration,
                                                   self.cutover.challenger_geometry,cutover_training)
            except (ValueError,KeyError) as grading_error:
                self.cutover_fallback = str(grading_error)
                self.cutover = replace(self.cutover,state='FAILED',
                                       reasons=self.cutover.reasons+('SWITCH_FAILED',),error=str(grading_error))
        if grading_scoring is None:
            grading_scoring = self._score_live(self.model,self.calibration,self.geometry,grading_training)
        else:
            self.scoring_model = self.cutover.challenger_model
            self.scoring_calibration = self.cutover.challenger_calibration
            self.scoring_geometry = self.cutover.challenger_geometry
        self.candidates = tuple(grading_scoring)
        self.data_key = grading_fingerprint({'payload':self.source.digest,'window':raw_clock,
                                     'estimator':self.model.describe(),'policy':'citralign-1',
                                     'cutover':self.cutover.public(),'scoring_sha256':self.scoring_model.parameters.get('fit_sha256','')})

    def _score_live(self,model,calibration,geometry,training):
        observed = {row.area for row in training}
        return [grading_judge(ticket,self.live_signals[ticket.reference],calibration,
                              grading_support_check(self.live_signals[ticket.reference],geometry,observed),model)
                for ticket in self.replay.live]

    def evidence(self):
        return {'source': {'delivered':self.source.delivery_count,'accepted':len(self.source.rows),
                            'rejected':len(self.source.rejected),'digest':self.source.digest},
                'replay':grading_embargo_audit(self.replay),'validation':self.validation.public(),
                'model':self.model.describe(),'calibration':self.calibration.public(),
                'cutover':self.cutover.public(),'scoring':{'role':'challenger' if self.cutover.switched else 'champion',
                                                        'fallback':self.cutover_fallback,
                                                        'fit_sha256':self.scoring_model.parameters.get('fit_sha256',''),
                                                        'calibration':self.scoring_calibration.public()},
                'geometry':self.geometry.inspect(),'shift':self.shift.public(),'as_of':self.clock.scored.isoformat()}

    def diagnostics(self):
        incoming = tuple(self.live_signals.values())
        evaluation = grading_paired(self.model,self.audit)
        return {'timeline':grading_clock_diagnostics(self.source.rows,self.replay,self.clock),
                'training_support':grading_feature_quality(self.training,self.geometry),
                'training_residuals':grading_grouped_fit_effects(self.model,self.training),
                'projection_boundaries':grading_low_high_accounts(self.model,incoming),
                'shift_alerts':grading_observable_shift_alerts(incoming,self.training,self.geometry),
                'flagged_signals':grading_summarize_feature_flags(incoming,self.geometry,{row.area for row in self.training}),
                'residuals':grading_audit_residuals(evaluation,self.calibration),
                'reliability':grading_reliability_points(evaluation,self.calibration),
                'operating_threshold':grading_choose_operating_threshold(grading_paired(self.model,self.calibration_rows),self.calibration),
                'outlier_reasons':grading_paired_historical_reasons(incoming,self.geometry,self.training),
                'audited_records':grading_scored_revisions(self.model,self.audit),
                'conditional_drift':grading_conditional_population(self.shift,self.training,incoming),
                'composition':grading_isolate_mix(self.training,incoming),
                'cutover':self.cutover.public(),
                'scoring_role':'challenger' if self.cutover.switched else 'champion',
                'capacity_sensitivity':grading_reserve_sensitivity(self.candidates,grading_BASE_CAPACITY,()),
                'area_impact':grading_availability_impact(self.candidates,grading_BASE_CAPACITY)}

    def preview(self, capacity=grading_BASE_CAPACITY, unavailable=()):
        scenario = {'capacity':capacity,'unavailable':sorted(set(unavailable))}
        plan = grading_build_plan(self.candidates,capacity,scenario['unavailable'])
        key = grading_fingerprint({'source':self.data_key,'scenario':scenario})
        return key, plan, scenario

    def document(self, capacity=grading_BASE_CAPACITY, unavailable=()):
        key,plan,scenario = self.preview(capacity,unavailable)
        return {'scenario':scenario,'fingerprint':key,'summary':plan.summary(),
                'queue':[grading_item.public() for grading_item in plan.queue], 'evidence':self.evidence()}

    def explain(self, reference):
        source = self.by_reference[reference]
        ticket = next(grading_item for grading_item in self.candidates if grading_item.reference==reference)
        return {**ticket.public(),'record':source.public(),
                'revisions':grading_revision_chain(self.source.rows,reference,self.clock.scored),
                'sensitivity':grading_local_sensitivity(self.scoring_model,self.live_signals[reference]),
                'measurement_bounds':grading_measurement_uncertainty(self.scoring_model,grading_perturbation_paths(source,self.scoring_geometry)),
                'importance':grading_attribution_breakdown(self.scoring_model,self.live_signals[reference]),
                'cutoff_transition':grading_cutoff_comparison(self.source.rows,reference,self.clock.calibration_end,self.clock.scored)}

    def rejection_manifest(self):
        return [asdict(grading_item) for grading_item in self.source.rejected]

    def difference(self, capacity, unavailable):
        before = self.preview()[1]
        after = self.preview(capacity,unavailable)[1]
        return {'before':before.summary(),'after':after.summary(),'changed':grading_affected(before,after)}
