"""Bounded-lookahead peak competition, before note classification."""
from experiments.pluck_cnn.detector import CnnPluckDetector


class PeakSelector:
    def __init__(self, gap, lookahead, centroid=False):
        self.gap, self.lookahead = gap, lookahead
        self.pending = []
        self.last = -10**12
        self.centroid = centroid
        self.leading = []

    def update(self, candidates, total):
        self.pending.extend(candidates)
        chosen = []
        while self.pending and self.pending[0]['sample'] + self.lookahead <= total:
            first = self.pending.pop(0)
            sample = first['sample']
            if sample - self.last < self.gap:
                continue
            competitors = [p for p in self.pending if p['sample'] - sample < self.gap]
            if any(p['score'] > first['score'] for p in competitors):
                self.leading.append(first)
                self.leading = [p for p in self.leading if sample-p['sample']<self.gap]
                continue
            if self.centroid:
                leading=[p for p in self.leading if sample-p['sample']<self.gap]
                group=[*leading,first]
                corrected=round(sum(p['sample']*p['score'] for p in group)/sum(p['score'] for p in group))
                chosen.append(dict(first,sample=corrected))
            else:
                chosen.append(first)
            self.last = sample
            self.leading.clear()
        return chosen


class ConfidencePeakDetector(CnnPluckDetector):
    def __init__(self, sr, path, threshold=.6, gap_s=.06, centroid=False):
        super().__init__(sr,path,threshold)
        self.competition_samples = round(gap_s*sr)
        self.lookahead += self.competition_samples
        self.centroid = centroid
        self.centroid_ready = True
        self.selection_delay = self.lookahead
        if centroid:
            self.lookahead += self.competition_samples
        self.selector = PeakSelector(self.competition_samples,self.selection_delay,self.centroid)
        self.raw_candidates = []

    def scan(self, ring):
        if ring.total < self._last_total:
            self.selector = PeakSelector(self.competition_samples,self.selection_delay,self.centroid)
            self.raw_candidates.clear()
            self.emitted.clear()
        before = len(self.emitted)
        overruns = self.overruns
        refractory, gap = self.refractory, self.predictor.gap_frames
        try:
            self.refractory = 0
            self.predictor.gap_frames = 0
            super().scan(ring)
        finally:
            self.refractory, self.predictor.gap_frames = refractory,gap
        candidates = self.emitted[before:]
        del self.emitted[before:]
        if self.overruns != overruns:
            self.selector = PeakSelector(self.competition_samples,self.selection_delay,self.centroid)
            return []
        self.raw_candidates.extend(candidates)
        chosen = self.selector.update([dict(c,sample=round(c['time']*self.sr)) for c in candidates],ring.total)
        if not self.centroid_ready:
            chosen=[dict(c,sample=round(c['time']*self.sr)) for c in chosen]
        for item in chosen:
            self.emitted.append(dict(time=item['sample']/self.sr,score=item['score'],reported_at=ring.total/self.sr))
        return [c['sample'] for c in chosen]
