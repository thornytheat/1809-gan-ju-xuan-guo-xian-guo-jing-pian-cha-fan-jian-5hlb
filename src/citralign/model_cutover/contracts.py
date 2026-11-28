from dataclasses import dataclass
from ..packline_score.contracts import grading_Calibration


@dataclass(frozen=True, slots=True)
class grading_ModelVersion:
    role: str
    estimator: str
    training_count: int
    fit_sha256: str
    calibration: grading_Calibration

    def public(self):
        return {'role': self.role, 'estimator': self.estimator,
                'training_count': self.training_count, 'fit_sha256': self.fit_sha256,
                'calibration': self.calibration.public()}


@dataclass(frozen=True, slots=True)
class grading_AreaComparison:
    area: str
    measured: int
    champion_error: float
    challenger_error: float

    @property
    def difference(self):
        return self.challenger_error - self.champion_error

    @property
    def regressed(self):
        return self.difference > 1e-9

    def public(self):
        return {'area': self.area, 'measured': self.measured,
                'champion': self.champion_error, 'challenger': self.challenger_error,
                'difference': self.difference, 'regressed': self.regressed}


@dataclass(frozen=True, slots=True)
class grading_Cutover:
    state: str
    reasons: tuple[str, ...]
    global_level: str
    global_alarm: bool
    trigger_areas: tuple[str, ...]
    within_area: tuple[dict, ...]
    training_cutoff: str
    training_count: int
    late_excluded: int
    deferred: tuple[dict, ...]
    champion: grading_ModelVersion
    challenger: grading_ModelVersion | None
    areas: tuple[grading_AreaComparison, ...]
    unmeasured: tuple[str, ...]
    error: str | None = None
    challenger_model: object | None = None
    challenger_calibration: grading_Calibration | None = None
    challenger_geometry: object | None = None

    @property
    def switched(self):
        return self.state == 'SWITCH'

    def public(self):
        return {'state': self.state, 'switched': self.switched, 'reasons': list(self.reasons),
                'global_level': self.global_level, 'global_alarm': self.global_alarm,
                'trigger_areas': list(self.trigger_areas), 'within_area': list(self.within_area),
                'training': {'cutoff': self.training_cutoff, 'count': self.training_count,
                             'late_excluded': self.late_excluded},
                'deferred': list(self.deferred),
                'champion': self.champion.public(),
                'challenger': self.challenger.public() if self.challenger else None,
                'areas': [grading_area.public() for grading_area in self.areas],
                'unmeasured_areas': list(self.unmeasured),
                'error': self.error}
