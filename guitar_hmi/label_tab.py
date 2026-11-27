"""Clickable, wrapping tablature drawn directly from the annotation list."""
import math

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QWidget


class LabelTab(QWidget):
    selected = Signal(int)
    left = 58
    column_width = 48
    row_height = 164
    staff_top = 38
    string_gap = 14

    def __init__(self, parent=None):
        super().__init__(parent)
        self.events = []
        self.sr = 48000
        self.current = -1
        self.setMinimumWidth(310)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAccessibleName('Tablature from your pluck labels')
        self.setAccessibleDescription('High E is the top line. Click a pluck column to select its label.')

    @property
    def columns(self):
        return max(3, int((self.width()-self.left-12)/self.column_width))

    def set_labels(self, events, sr, current=-1):
        # This view never changes labels or infers a string/fret from the audio.
        self.events, self.sr, self.current = events, sr, current
        self._size_to_labels()
        self.update()

    def set_current(self, current):
        self.current = current
        self.update()

    def _size_to_labels(self):
        systems = max(1, math.ceil(len(self.events)/self.columns))
        self.setMinimumHeight(systems*self.row_height)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._size_to_labels()

    def note_rect(self, index):
        system, column = divmod(index, self.columns)
        return QRectF(self.left+column*self.column_width, system*self.row_height+5,
                      self.column_width, self.row_height-10)

    def index_at(self, point):
        if point.x() < self.left or point.y() < 0:
            return -1
        column = int((point.x()-self.left)/self.column_width)
        system = int(point.y()/self.row_height)
        index = system*self.columns+column
        return index if column < self.columns and index < len(self.events) else -1

    def mousePressEvent(self, event):
        index = self.index_at(event.position())
        if event.button() == Qt.LeftButton and index >= 0:
            self.setFocus()
            self.selected.emit(index)
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        index = self.index_at(event.position())
        self.setCursor(Qt.PointingHandCursor if index >= 0 else Qt.ArrowCursor)
        if index >= 0:
            label = self.events[index]
            position = (f"string {label['string']}, fret {label['fret']}"
                        if label['string'] is not None and label['fret'] is not None else 'position needs checking')
            state = 'Needs review' if label['uncertain'] else 'Checked'
            self.setToolTip(f"Pluck {index+1} · {label['sample']/self.sr:.3f} s · {position} · {state}")
        else:
            self.setToolTip('')
        super().mouseMoveEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        background = QColor('#111827')
        painter.fillRect(self.rect(), background)
        first = max(0,event.rect().top()//self.row_height)
        last = min(max(1,math.ceil(len(self.events)/self.columns)),
                   event.rect().bottom()//self.row_height+1)
        for system in range(first,last):
            top = system*self.row_height
            painter.setFont(QFont('Consolas',10))
            for string,name in enumerate(('1 e','2 B','3 G','4 D','5 A','6 E')):
                y = top+self.staff_top+string*self.string_gap
                painter.setPen(QColor('#94a3b8'))
                painter.drawText(QRectF(8,y-9,42,18),Qt.AlignVCenter|Qt.AlignRight,name)
                painter.setPen(QPen(QColor('#475569'),1))
                painter.drawLine(self.left,y,self.width()-12,y)
            for column in range(self.columns):
                index = system*self.columns+column
                if index >= len(self.events):
                    break
                label = self.events[index]
                rect = self.note_rect(index)
                x = rect.center().x()
                if index == self.current:
                    painter.fillRect(rect,QColor(250,204,21,22))
                    painter.setPen(QPen(QColor('#facc15'),1))
                    painter.drawRoundedRect(rect.adjusted(1,1,-1,-1),4,4)
                color = QColor('#fb923c' if label['uncertain'] else '#4ade80')
                painter.setFont(QFont('Segoe UI',8))
                painter.setPen(color)
                painter.drawText(QRectF(rect.left(),top+8,rect.width(),18),Qt.AlignCenter,f'#{index+1}')
                string = label['string']
                y = top+self.staff_top+(string-1)*self.string_gap if string else top+124
                text = str(label['fret']) if label['fret'] is not None else '?'
                if not string:
                    text = '?'
                note = QRectF(x-14,y-10,28,20)
                painter.fillRect(note,background)
                painter.setFont(QFont('Consolas',12,QFont.Bold))
                painter.drawText(note,Qt.AlignCenter,text)
                painter.setFont(QFont('Segoe UI',8))
                painter.setPen(QColor('#94a3b8'))
                painter.drawText(QRectF(rect.left(),top+140,rect.width(),18),Qt.AlignCenter,
                                 f"{label['sample']/self.sr:.3f}s")
        if not self.events:
            painter.setFont(QFont('Segoe UI',10))
            painter.setPen(QColor('#94a3b8'))
            painter.fillRect(QRectF(self.left,56,self.width()-self.left-12,32),background)
            painter.drawText(QRectF(self.left+8,56,self.width()-self.left-24,32),Qt.AlignCenter,
                             'Your pluck labels will appear here')
