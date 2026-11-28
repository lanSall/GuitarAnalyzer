"""Inspect model comparisons and the exact mistakes behind each score."""
import sys
from pathlib import Path

from PySide6.QtCore import QProcess, Qt, QThread, Signal, Slot
from PySide6.QtGui import QDesktopServices
from PySide6.QtCore import QUrl
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QFileDialog, QFormLayout,
    QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget, QListWidgetItem,
    QMessageBox, QProgressBar, QPushButton, QSpinBox, QSplitter, QStackedWidget,
    QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

from .analyzer_options import ANALYZERS, DEFAULT_ANALYZER, ROOT
from .benchmark import (BenchmarkCancelled, REPORT_DIR, export_errors, run_benchmark,
                        save_report, scan_recordings)
from .review_files import REVIEW_DIR
from .ui import STYLE
from .resources import disconnect, on_app_quit


class BenchmarkWorker(QThread):
    progress = Signal(int,str)
    ready = Signal(object,object)
    failed = Signal(str)

    def __init__(self, options, parent=None):
        super().__init__(parent)
        self.options = options

    def run(self):
        try:
            report = run_benchmark(**self.options,progress=self.progress.emit,cancelled=self.isInterruptionRequested)
            if self.isInterruptionRequested():
                raise BenchmarkCancelled('Benchmark cancelled; no report was saved')
            try:
                saved = (str(save_report(report)), None)
            except OSError as exc:
                saved = (None, str(exc))
            self.ready.emit(report,saved)
        except Exception as exc:
            self.failed.emit(str(exc))


def _table(headers):
    table = QTableWidget(0,len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setEditTriggers(QAbstractItemView.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectRows)
    table.setSelectionMode(QAbstractItemView.SingleSelection)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
    table.horizontalHeader().setStretchLastSection(True)
    table.setMinimumHeight(120)
    return table


def _row(table, values, data=None):
    row = table.rowCount()
    table.insertRow(row)
    for col,value in enumerate(values):
        item = QTableWidgetItem(str(value))
        item.setToolTip(str(value))
        if col==0:
            item.setData(Qt.UserRole,data)
        table.setItem(row,col,item)


class BenchmarkWindow(QWidget):
    def __init__(self, profiles=None, directory=REVIEW_DIR, source='verified', partition='development',
                 events=24, seed=1, tolerance_ms=50):
        super().__init__()
        self._closed = False
        self._quit_connection = on_app_quit(self.shutdown)
        self.worker = None
        self.report = None
        self.report_path = None
        self._close_when_done = False
        self.setWindowTitle('Guitar Analyzer — Accuracy benchmark')
        self.setStyleSheet(STYLE)
        self.resize(1200,900)
        self.setMinimumSize(980,700)
        root = QVBoxLayout(self)
        intro = QLabel('Compare models on the same audio. Verified recordings measure your playing; '
                       'simulation is a separate stress test. Single-note Picking only.')
        intro.setWordWrap(True)
        root.addWidget(intro)
        self.splitter = QSplitter(Qt.Vertical)
        root.addWidget(self.splitter,1)
        self.config = QWidget()
        config = QHBoxLayout(self.config)
        config.setContentsMargins(0,0,0,0)
        model_box = QGroupBox('Models to compare')
        model_layout = QVBoxLayout(model_box)
        self.models = QListWidget()
        for key,name in ANALYZERS.items():
            item = QListWidgetItem(name)
            item.setToolTip(name)
            item.setData(Qt.UserRole,key)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if key in (profiles or [DEFAULT_ANALYZER]) else Qt.Unchecked)
            self.models.addItem(item)
        model_layout.addWidget(self.models)
        config.addWidget(model_box,2)
        data_box = QGroupBox('Test audio')
        data_layout = QVBoxLayout(data_box)
        source_row = QHBoxLayout()
        self.source = QComboBox()
        self.source.addItem('Verified recordings','verified')
        self.source.addItem('Synthetic stress test','synthetic')
        self.source.setCurrentIndex(self.source.findData(source))
        source_row.addWidget(self.source,1)
        source_row.addWidget(QLabel('Match within ±'))
        self.tolerance = QSpinBox()
        self.tolerance.setRange(1,250)
        self.tolerance.setValue(tolerance_ms)
        self.tolerance.setSuffix(' ms')
        self.tolerance.setToolTip('Predictions are paired to labels by time only, without using pitch or string.')
        source_row.addWidget(self.tolerance)
        data_layout.addLayout(source_row)
        self.pages = QStackedWidget()
        real = QWidget()
        real_layout=QVBoxLayout(real)
        real_layout.setContentsMargins(0,0,0,0)
        folder_row = QHBoxLayout()
        self.directory = QLineEdit(str(directory))
        folder_row.addWidget(self.directory,1)
        browse = QPushButton('Browse…')
        browse.clicked.connect(self._browse)
        folder_row.addWidget(browse)
        self.scan_btn = QPushButton('Scan')
        self.scan_btn.clicked.connect(self._scan)
        folder_row.addWidget(self.scan_btn)
        real_layout.addLayout(folder_row)
        partition_row = QHBoxLayout()
        self.partition = QComboBox()
        self.partition.addItem('Development recordings','development')
        self.partition.addItem('Holdout — final check only','holdout')
        self.partition.setCurrentIndex(self.partition.findData(partition))
        partition_row.addWidget(self.partition,1)
        all_btn=QPushButton('Select all')
        all_btn.clicked.connect(lambda:self._check_takes(True))
        none_btn=QPushButton('Clear selection')
        none_btn.clicked.connect(lambda:self._check_takes(False))
        partition_row.addWidget(all_btn)
        partition_row.addWidget(none_btn)
        real_layout.addLayout(partition_row)
        self.takes = QListWidget()
        self.takes.setMinimumHeight(75)
        real_layout.addWidget(self.takes,1)
        self.scan_status = QLabel()
        self.scan_status.setWordWrap(True)
        real_layout.addWidget(self.scan_status)
        self.pages.addWidget(real)
        simulated = QWidget()
        synthetic_layout=QFormLayout(simulated)
        self.events = QSpinBox()
        self.events.setRange(6,200)
        self.events.setValue(events)
        self.seed = QSpinBox()
        self.seed.setRange(0,2147483647)
        self.seed.setValue(seed)
        synthetic_layout.addRow('Plucks per scenario',self.events)
        synthetic_layout.addRow('Repeatable seed',self.seed)
        synthetic_note=QLabel('Normal • soft • fast string changes • repeated notes • ringing strings • quiet\n\n'
            'Frets 0–5 on all six strings. Quiet measures false detections. Synthetic sounds differ from '
            'your guitar; these scores are not a real-world accuracy estimate.')
        synthetic_note.setWordWrap(True)
        synthetic_layout.addRow(synthetic_note)
        self.pages.addWidget(simulated)
        data_layout.addWidget(self.pages,1)
        config.addWidget(data_box,3)
        self.splitter.addWidget(self.config)
        self.summary = _table(['Model','Exact / expected','Pitch / expected','Missed','Extra','Delay ms','Speed'])
        self.splitter.addWidget(self.summary)
        self.details = QTabWidget()
        self.errors = _table(['Model','Take','Time (s)','Expected','Predicted','Result'])
        self.positions = _table(['Model','String','Fret','Note','Expected','Correct','Missed','Wrong pitch','Wrong position'])
        self.conditions = _table(['Model','Take / scenario','Exact / expected','Missed','Extra','Timing error ms'])
        self.details.addTab(self.errors,'Mistakes')
        self.details.addTab(self.positions,'By string / fret')
        self.details.addTab(self.conditions,'By recording / scenario')
        self.splitter.addWidget(self.details)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setSizes([270,160,250])
        self.notes = QLabel('Choose your models and checked recordings, then Run benchmark. '
                            'Exact positions include missed notes in the denominator; extras are counted separately.')
        self.notes.setWordWrap(True)
        root.addWidget(self.notes)
        self.progress = QProgressBar()
        self.progress.setRange(0,100)
        root.addWidget(self.progress)
        self.status = QLabel('Ready')
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        buttons=QHBoxLayout()
        self.run_btn=QPushButton('Run benchmark')
        self.run_btn.clicked.connect(self._start)
        buttons.addWidget(self.run_btn)
        self.cancel_btn=QPushButton('Cancel run')
        self.cancel_btn.clicked.connect(self._cancel)
        buttons.addWidget(self.cancel_btn)
        self.open_btn=QPushButton('Review selected mistake')
        self.open_btn.clicked.connect(self._open_take)
        buttons.addWidget(self.open_btn)
        self.export_btn=QPushButton('Export mistakes CSV…')
        self.export_btn.clicked.connect(self._export)
        buttons.addWidget(self.export_btn)
        self.folder_btn=QPushButton('Open report folder')
        self.folder_btn.clicked.connect(self._open_report_folder)
        buttons.addWidget(self.folder_btn)
        buttons.addStretch()
        root.addLayout(buttons)
        self.source.currentIndexChanged.connect(self._source_changed)
        self.partition.currentIndexChanged.connect(self._scan)
        self.directory.textChanged.connect(lambda: (self.takes.clear(),self.scan_status.setText('Press Scan to list this folder.')))
        self.errors.itemSelectionChanged.connect(self._sync_buttons)
        self._source_changed()
        self._scan()
        self._sync_buttons()

    def _source_changed(self):
        self.pages.setCurrentIndex(1 if self.source.currentData()=='synthetic' else 0)

    def _browse(self):
        path=QFileDialog.getExistingDirectory(self,'Choose review recordings',self.directory.text())
        if path:
            self.directory.setText(path)
            self._scan()

    def _check_takes(self, checked):
        for i in range(self.takes.count()):
            self.takes.item(i).setCheckState(Qt.Checked if checked else Qt.Unchecked)

    def _scan(self):
        self.takes.clear()
        try:
            scanned=scan_recordings(self.directory.text(),self.partition.currentData())
            for take in scanned['takes']:
                item=QListWidgetItem(f'{take["name"]} · {take["plucks"]} plucks · {take["duration_s"]:.1f} s')
                item.setData(Qt.UserRole,take['path'])
                item.setToolTip(take['path'])
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                item.setCheckState(Qt.Checked)
                self.takes.addItem(item)
            self.scan_status.setText(f'{len(scanned["takes"])} verified takes · {len(scanned["skipped"])} draft/other partition skipped · '
                f'{len(scanned["invalid"])} invalid. Exact duplicate audio counts once.')
            self.scan_status.setToolTip('\n'.join(f'{x["path"]}: {x["error"]}' for x in scanned['invalid']))
        except (OSError,ValueError,RuntimeError) as exc:
            self.scan_status.setText(str(exc))

    def _options(self):
        return dict(profiles=[self.models.item(i).data(Qt.UserRole) for i in range(self.models.count())
                             if self.models.item(i).checkState()==Qt.Checked],
            paths=[self.takes.item(i).data(Qt.UserRole) for i in range(self.takes.count())
                   if self.takes.item(i).checkState()==Qt.Checked],
            partition=self.partition.currentData(),synthetic=self.source.currentData()=='synthetic',
            events=self.events.value(),seed=self.seed.value(),tolerance_ms=self.tolerance.value())

    def _start(self):
        if self.worker is not None:
            return
        options=self._options()
        if not options['profiles'] or (not options['synthetic'] and not options['paths']):
            self.status.setText('Select a model and at least one verified recording, or choose Synthetic stress test.')
            return
        self.report=self.report_path=None
        for table in (self.summary,self.errors,self.positions,self.conditions):
            table.setRowCount(0)
        self.progress.setValue(0)
        self.worker=BenchmarkWorker(options,self)
        self.worker.progress.connect(self._progress)
        self.worker.ready.connect(self._ready)
        self.worker.failed.connect(self.status.setText)
        self.worker.finished.connect(self._finished)
        self._sync_buttons()
        self.worker.start()

    @Slot(int,str)
    def _progress(self, percent, text):
        self.progress.setValue(percent)
        self.status.setText(text)

    @Slot(object,object)
    def _ready(self, report, saved):
        if self._closed:
            return
        self.report=report
        self.report_path=saved[0]
        self._display(report)
        self.status.setText(f'Saved report: {self.report_path}' if self.report_path else
            f'Results complete, but report save failed: {saved[1]}')
        self.status.setToolTip(self.report_path or '')

    def _display(self, report):
        for table in (self.summary,self.errors,self.positions,self.conditions):
            table.setRowCount(0)
        number=lambda value: '—' if value is None else f'{value:.1f}'
        ratio=lambda a,b: f'{a}/{b} ({a/b:.1%})' if b else f'{a}/0 (no labeled notes)'
        for profile,result in report['profiles'].items():
            c=result['counts']
            _row(self.summary,[profile,ratio(c['position_correct'],c['expected']),ratio(c['pitch_correct'],c['expected']),
                c['missed'],c['extra'],number(result['audio_decision_delay_ms']),
                number(result['speed'])+'×' if result['speed'] is not None else '—'])
            for mistake in result['errors']:
                _row(self.errors,[profile,mistake['take'],f'{mistake["time_s"]:.3f}',mistake['expected'],
                    mistake['predicted'],mistake['result']],dict(mistake,profile=profile))
            for p in result['positions']:
                _row(self.positions,[profile,p['string'],p['fret'],p['note'],p['expected'],p['correct'],
                                     p['missed'],p['wrong_pitch'],p['wrong_position']])
            for take in result['takes']:
                c=take['counts']
                timing=[abs(r['timing_error_ms']) for r in take['records'] if r['timing_error_ms'] is not None]
                _row(self.conditions,[profile,take['name'],ratio(c['position_correct'],c['expected']),c['missed'],c['extra'],
                                      number(sum(timing)/len(timing) if timing else None)])
        kind='SYNTHETIC STRESS — not real-world accuracy.' if report['source']=='synthetic' else (
            'VERIFIED '+report['partition'].upper()+' RECORDINGS — independence from training/tuning is not established.')
        self.notes.setText(f'{kind} ±{report["tolerance_ms"]} ms matching. '
            f'{len(report["skipped_duplicates"])} duplicate copies skipped. '
            'Correct / expected includes misses; extras are separate. Delay is audio decision time; speed excludes loading.')
        self.notes.setToolTip(report['limitations'])
        self._sync_buttons()

    def _selected_mistake(self):
        item=self.errors.item(self.errors.currentRow(),0)
        return item.data(Qt.UserRole) if item is not None else None

    def _sync_buttons(self):
        busy=self.worker is not None
        self.config.setEnabled(not busy)
        self.run_btn.setEnabled(not busy)
        self.cancel_btn.setEnabled(busy)
        mistake=self._selected_mistake()
        self.open_btn.setEnabled(not busy and bool(mistake and mistake['file']))
        self.export_btn.setEnabled(not busy and self.report is not None)
        self.folder_btn.setEnabled(not busy and self.report_path is not None)

    def _cancel(self):
        if self.worker is not None:
            self.worker.requestInterruption()
            self.cancel_btn.setEnabled(False)
            self.status.setText('Cancelling benchmark…')

    @Slot()
    def _finished(self):
        if self.worker is None:
            return
        # finished is emitted before native thread cleanup; join before closing Qt.
        self.worker.wait()
        self.worker.deleteLater()
        self.worker=None
        self._sync_buttons()
        if self._close_when_done:
            self.close()

    def _open_take(self):
        mistake=self._selected_mistake()
        if mistake and mistake['file']:
            ok,_=QProcess.startDetached(sys.executable,[str(ROOT/'run_review.py'),'--file',mistake['file'],
                '--analyzer',mistake['profile'],'--mode','picking','--cursor',str(mistake['time_s'])],str(ROOT))
            if not ok:
                QMessageBox.warning(self,'Could not open review','Open the take manually in Review / record audio.')

    def _open_report_folder(self):
        if self.report_path:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(self.report_path).parent)))

    def _export(self):
        if self.report is None:
            return
        path,_=QFileDialog.getSaveFileName(self,'Export benchmark mistakes',str(REPORT_DIR/'mistakes.csv'),'CSV (*.csv)')
        if path:
            try:
                export_errors(self.report,path)
                self.status.setText('Exported mistakes: '+path)
            except OSError as exc:
                QMessageBox.warning(self,'Could not export mistakes',str(exc)+'\nChoose a new filename; existing files are preserved.')

    def closeEvent(self,event):
        if self.worker is not None:
            self._close_when_done=True
            self._cancel()
            event.ignore()
        else:
            self.shutdown()
            super().closeEvent(event)

    def shutdown(self):
        if self._closed:
            return
        self._closed = True
        disconnect(self._quit_connection)
        worker, self.worker = self.worker, None
        if worker is not None:
            worker.requestInterruption()
            worker.wait()
            worker.deleteLater()
