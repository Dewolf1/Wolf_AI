"""Native, floating Wolf voice panel. Run from the repository root."""

import asyncio
import math
import sys
from collections import deque
from contextlib import suppress
from pathlib import Path
from time import monotonic

from dotenv import load_dotenv
from PyQt5.QtCore import QPointF, QRect, Qt
from PyQt5.QtGui import QColor, QFont, QPainter, QPen, QPolygonF, QRadialGradient, QRegion
from PyQt5.QtWidgets import QApplication, QMenu, QWidget

if __package__:
    from .voice import conversation
else:
    from voice import conversation

IDLE = "Click to start mic"
CYAN = "#75eee0"
VIOLET = "#acbfff"


class Panel(QWidget):
    def __init__(self):
        super().__init__(flags=Qt.Tool | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self.setWindowTitle("Wolf Voice")
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setFixedSize(382, 182)
        self.status = IDLE
        self.reset_captions()
        self.samples = {}
        self.level = 0.0
        self.phase = 0.0
        self.reply_mix = 0.0
        self.last_frame = monotonic()
        self.drag_offset = None
        self.press_global = None
        self.native_drag = False
        self.call = None
        self.closing = False
        self.subtitles = False
        self.dragging = False
        self.setAccessibleName("Wolf voice. Click to talk, C for subtitles")
        self.setToolTip(
            "Click to start or end mic · Drag to move · C for subtitles · Right-click for controls"
        )
        self.logo_region = QRegion(QRect(self.width() // 2 - 57, 3, 114, 114), QRegion.Ellipse)
        self.setMask(self.logo_region)
        area = QApplication.primaryScreen().availableGeometry()
        self.move(area.center().x() - self.width() // 2, area.bottom() - self.height() - 32)

    def toggle(self):
        if self.call:
            if not self.call.cancelling():
                self.call.cancel()
        else:
            self.status = "Connecting…"
            self.reset_captions()
            self.setToolTip("Click to end mic · C for subtitles · Right-click for controls")
            self.call = asyncio.create_task(conversation(self))
            self.call.add_done_callback(self.finished)

    def finished(self, task):
        self.call = None
        self.samples.clear()
        self.reset_captions()
        self.status = IDLE
        if not task.cancelled() and (error := task.exception()):
            self.status = str(error) or type(error).__name__
        self.update()
        self.setToolTip(self.status + " · C for subtitles")
        if self.status != IDLE and not self.closing:
            from PyQt5.QtWidgets import QToolTip

            QToolTip.showText(self.mapToGlobal(self.rect().center()), self.status, self)

    def toggle_subtitles(self):
        self.subtitles = not self.subtitles
        self.update()

    def contextMenuEvent(self, event):
        menu = QMenu(self)
        menu.setAttribute(Qt.WA_DeleteOnClose)
        menu.addAction("End session" if self.call else "Start mic", self.toggle)
        captions = menu.addAction("Subtitles", self.toggle_subtitles)
        captions.setCheckable(True)
        captions.setChecked(self.subtitles)
        menu.addAction("Close Wolf", self.close)
        menu.popup(event.globalPos())

    def closeEvent(self, event):
        self.closing = True
        if self.call:
            self.toggle()
        event.accept()

    def keyPressEvent(self, event):
        if event.isAutoRepeat():
            return
        if event.key() == Qt.Key_Escape:
            self.close()
        elif event.key() == Qt.Key_C:
            self.toggle_subtitles()
        elif event.key() in (Qt.Key_Space, Qt.Key_Return):
            self.toggle()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.press_global = event.globalPos()
            self.drag_offset = self.press_global - self.frameGeometry().topLeft()
            self.dragging = False
            self.native_drag = False

    def mouseMoveEvent(self, event):
        if self.press_global is None or not event.buttons() & Qt.LeftButton:
            return
        if not self.dragging:
            distance = (event.globalPos() - self.press_global).manhattanLength()
            if distance < QApplication.startDragDistance():
                return
            self.dragging = True
            # Wayland gives the compositor ownership of interactive window moves.
            self.native_drag = self.windowHandle().startSystemMove()
        if not self.native_drag:
            self.move(event.globalPos() - self.drag_offset)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self.press_global is not None:
            distance = (event.globalPos() - self.press_global).manhattanLength()
            if not self.dragging and distance < QApplication.startDragDistance():
                self.toggle()
            self.press_global = None
            self.drag_offset = None

    def reset_captions(self):
        self.caption = ""
        self.segment = None
        self.pending = deque(maxlen=64)
        self.last_voice = 0.0
        self.caption_until = 0.0
        self.heard_segment = False

    def queue_caption(self, segment, text, due):
        if segment != self.segment:
            self.pending.clear()
            # The first transcript may arrive after the first audible block.
            if self.segment is not None:
                self.heard_segment = False
            self.segment = segment
        self.pending.append((due, " ".join(text.split()[-9:])))

    def advance_captions(self, now):
        if not self.heard_segment:
            return
        while self.pending and self.pending[0][0] <= now:
            _, self.caption = self.pending.popleft()
            self.caption_until = now + 1.5

    def rendered(self, level):
        now = monotonic()
        self.samples["Wolf"] = (level, now)
        if level <= 0.015:
            return
        self.last_voice = now
        if not self.heard_segment:
            self.caption = ""
            self.heard_segment = True
        self.caption_until = now + 1.5

    def paintEvent(self, event):
        now = monotonic()
        levels = {k: v for k, (v, ts) in self.samples.items() if now - ts < 0.18}
        elapsed = min(0.05, now - self.last_frame)
        self.last_frame = now
        mic, reply = levels.get("You", 0), levels.get("Wolf", 0)
        target = max(mic, reply)
        response = 0.035 if target > self.level else 0.12
        self.level += (target - self.level) * -math.expm1(-elapsed / response)
        level = self.level
        speaking = level > 0.035
        if target > 0.025:
            mix = reply / max(0.001, mic + reply)
            self.reply_mix += (mix - self.reply_mix) * -math.expm1(-elapsed / 0.09)
        elif not speaking:
            self.reply_mix *= math.exp(-elapsed / 0.14)
        waiting = self.call and self.status not in ("Listening", "Thinking")
        if speaking or waiting or self.status == "Thinking":
            self.phase = (self.phase + elapsed * (2 + 3 * level)) % math.tau
        mic_color, reply_color = QColor(CYAN), QColor(VIOLET)
        color = QColor.fromRgbF(
            *(
                x + (y - x) * self.reply_mix
                for x, y in zip(mic_color.getRgbF(), reply_color.getRgbF(), strict=True)
            )
        )
        if not self.call:
            color = QColor("#639b9b" if self.status == IDLE else "#ff927d")
        elif waiting or (self.status == "Thinking" and not speaking):
            color = QColor("#f1c483")
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.save()
        p.translate(self.width() / 2, 60)
        glow = QRadialGradient(0, 0, 56)
        glow.setColorAt(0, color.darker(210))
        glow.setColorAt(1, QColor(13, 29, 36, 0))
        p.setPen(Qt.NoPen)
        p.setBrush(glow)
        p.drawEllipse(QPointF(), 55, 55)
        for i in range(60):
            p.setPen(QPen(color if i % 5 == 0 else QColor("#456069"), 1))
            p.drawLine(QPointF(0, -53), QPointF(0, -48 if i % 5 == 0 else -51))
            p.rotate(6)
        p.setBrush(Qt.NoBrush)
        phase = self.phase
        if waiting:
            p.setPen(QPen(color, 2.5))
            p.drawArc(-55, -55, 110, 110, int(-math.degrees(phase) * 16), 80 * 16)
        for ring in range(8):
            ink = QColor(color)
            ink.setAlpha(70 + ring * 17)
            p.setPen(QPen(ink, 1))
            points = []
            for i in range(96):
                a = math.tau * i / 96
                r = 29 + ring * 1.7 + (2 + level * 10) * math.sin(3 * a + phase + ring * 0.2)
                points.append(QPointF(r * math.cos(a), r * math.sin(a)))
            p.drawPolygon(QPolygonF(points))
        p.setPen(QPen(color, 1.6))
        p.setBrush(QColor("#132a32"))
        p.drawPolygon(
            QPolygonF(
                [
                    QPointF(x, y)
                    for x, y in [
                        (-17, -16),
                        (-5, -10),
                        (5, -10),
                        (17, -16),
                        (13, 3),
                        (0, 18),
                        (-13, 3),
                    ]
                ]
            )
        )
        for sign in [-1, 1]:
            p.drawLine(QPointF(15 * sign, -12), QPointF(5 * sign, 2))
            p.drawLine(QPointF(5 * sign, 2), QPointF(0, 12))
        p.restore()
        visible = self.subtitles and self.caption and now < self.caption_until
        region = self.logo_region
        if visible:
            p.setFont(QFont("Inter", 12, QFont.DemiBold))
            flags = Qt.AlignHCenter | Qt.AlignTop | Qt.TextWordWrap
            bounds = QRect(4, 120, self.width() - 8, 58)
            text = self.caption
            while (
                p.fontMetrics().boundingRect(bounds, flags, text).height() > bounds.height()
                and " " in text
            ):
                text = text.split(" ", 1)[1]
            region = region.united(QRegion(bounds))
            p.setPen(QColor("#111b24"))
            for x, y in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                p.drawText(bounds.translated(x, y), flags, text)
            p.setPen(QColor("#f2f8ff"))
            p.drawText(bounds, flags, text)
        if self.mask() != region:
            self.setMask(region)


async def run():
    app = QApplication(sys.argv)
    panel = Panel()
    panel.show()
    print("Wolf native overlay opened", flush=True)
    while not panel.closing:
        app.processEvents()
        if panel.call or panel.level > 0.001 or panel.reply_mix > 0.001:
            panel.update()
        await asyncio.sleep(1 / 60)
    if panel.call:
        with suppress(asyncio.CancelledError):
            await panel.call


if __name__ == "__main__":
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    asyncio.run(run())
