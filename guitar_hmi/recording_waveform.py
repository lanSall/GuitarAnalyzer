"""Incremental, unnormalized waveform overview for recording and review."""
import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal


class RecordingWaveform(pg.PlotWidget):
    cursor_requested = Signal(float)

    def __init__(self, sr, parent=None):
        super().__init__(parent=parent)
        self.sr = sr
        self.hop = max(1, round(sr*.005))
        self.setBackground('#000000')
        self.setMinimumHeight(95)
        self.setMouseEnabled(x=True, y=False)
        self.setLabel('bottom', 'Recording time', units='s')
        self.setTitle('Recording — click to choose a section; triangles = model plucks',
                      color='#94a3b8', size='9pt')
        self.curve = self.plot(pen='#38bdf8')
        self.curve.setDownsampling(auto=True, method='peak')
        self.curve.setClipToView(True)
        self.region = pg.LinearRegionItem(movable=False,
            brush=(250,204,21,25), pen=pg.mkPen('#a16207'))
        self.region.setZValue(-5)
        self.addItem(self.region)
        self.cursor = pg.InfiniteLine(0, pen=pg.mkPen('#facc15', width=2))
        self.addItem(self.cursor)
        self.playhead = pg.InfiniteLine(0, pen=pg.mkPen('#f472b6', width=2),
            label='Model', labelOpts=dict(position=.85,color='#f472b6'))
        self.playhead.setZValue(20)
        self.playhead.hide()
        self.addItem(self.playhead)
        self.detections = pg.ScatterPlotItem(symbol='t',size=7,pen=None,brush='#38bdf8')
        self.addItem(self.detections)
        self.scene().sigMouseClicked.connect(self._clicked)
        self.reset()

    def reset(self):
        self.samples = 0
        self._mins, self._maxs = [], []
        self._tail = np.zeros(0,np.float32)
        self._detection_times = []
        self._floor = 0.
        self.curve.setData([],[])
        self.detections.setData([],[])
        self.playhead.hide()
        self.setXRange(0,1,padding=0)

    def append(self, samples):
        samples = np.asarray(samples,np.float32)
        if not len(samples):
            return
        self.samples += len(samples)
        combined = np.r_[self._tail,samples]
        count = len(combined)//self.hop
        if count:
            groups = combined[:count*self.hop].reshape(-1,self.hop)
            self._mins.append(groups.min(1))
            self._maxs.append(groups.max(1))
        self._tail = combined[count*self.hop:].copy()

    def refresh(self, fit=False):
        low = np.concatenate(self._mins) if self._mins else np.zeros(0,np.float32)
        high = np.concatenate(self._maxs) if self._maxs else np.zeros(0,np.float32)
        if len(self._tail):
            low = np.r_[low,self._tail.min()]
            high = np.r_[high,self._tail.max()]
        values = np.column_stack([low,high]).ravel()
        times = np.repeat(np.arange(len(low))*self.hop/self.sr,2)
        self.curve.setData(times,values)
        self._floor = float(low.min()) if len(low) else 0.
        self.set_detections(self._detection_times)
        if fit:
            self.fit_recording()

    def fit_recording(self):
        self.setXRange(0,max(self.samples/self.sr,.01),padding=.01)

    def zoom_to(self, time, before=.5, after=.8):
        self.setXRange(max(0,time-before),min(self.samples/self.sr,time+after),padding=.02)

    def set_detections(self, times):
        self._detection_times = list(times)
        self.detections.setData(self._detection_times,[self._floor]*len(self._detection_times))

    def set_position(self, seconds, label='Model'):
        self.playhead.setPos(min(self.samples/self.sr,max(0,seconds)))
        self.playhead.label.setFormat(label)
        self.playhead.show()

    def _clicked(self, event):
        if event.button() == Qt.LeftButton and self.plotItem.vb.sceneBoundingRect().contains(event.scenePos()):
            time = self.plotItem.vb.mapSceneToView(event.scenePos()).x()
            self.cursor_requested.emit(max(0,min(self.samples/self.sr,time)))
