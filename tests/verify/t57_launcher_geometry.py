"""Off-screen regression test for launcher sizing, compact layouts, and notifications."""
import os
import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["AKAYUKI_QT_NOEXEC"] = "1"
os.environ["AKAYUKI_QT_NOSHOW"] = "1"

with tempfile.TemporaryDirectory() as tmp:
    os.environ["AKAYUKI_SETTINGS"] = str(pathlib.Path(tmp) / "settings.json")
    import akayuki_qt as aq  # noqa: E402
    from PySide6.QtCore import QEvent, Qt  # noqa: E402
    from PySide6.QtGui import QKeyEvent  # noqa: E402
    from PySide6.QtWidgets import QApplication  # noqa: E402

    window = aq.run_ui(snow=False, motion=False, online=False)
    screen = QApplication.instance().primaryScreen()
    try:
        if screen:
            available = screen.availableGeometry()
            geometry = window.geometry()
            fits = (geometry.width() <= available.width() and geometry.height() <= available.height()
                    and available.contains(geometry))
            print(f"{'PASS' if fits else 'FAIL'} launcher geometry {geometry} within {available}")
            if not fits:
                raise SystemExit("initial launcher does not fit the available screen")
        else:
            print("SKIP no primary screen reported")

        window.apply_responsive_layout(640)
        compact = (window.split.orientation() == Qt.Orientation.Vertical and window.hero_widget.isHidden()
                   and window.brand_kicker.isHidden())
        print(f"{'PASS' if compact else 'FAIL'} compact launcher layout")
        if not compact:
            raise SystemExit("compact launcher layout did not activate")

        window.apply_responsive_layout(1000, 600)
        short_screen = (window.split.orientation() == Qt.Orientation.Horizontal
                        and window.hero_widget.isHidden())
        print(f"{'PASS' if short_screen else 'FAIL'} short-screen layout")
        if not short_screen:
            raise SystemExit("short-screen layout did not activate")

        window.apply_responsive_layout(1200)
        desktop = (window.split.orientation() == Qt.Orientation.Horizontal and not window.hero_widget.isHidden()
                   and not window.brand_kicker.isHidden())
        print(f"{'PASS' if desktop else 'FAIL'} desktop launcher layout")
        if not desktop:
            raise SystemExit("desktop launcher layout did not activate")

        window.setMinimumSize(1, 1)
        window.resize(640, 640)
        QApplication.processEvents()
        window.apply_responsive_layout()
        window.toggle_models()
        menu_fits = window.bg.rect().contains(window.menu.geometry())
        print(f"{'PASS' if menu_fits else 'FAIL'} model menu stays within a compact window")
        if not menu_fits:
            raise SystemExit("model menu overflows the compact window")
        window.menu.close_menu()

        window.resize(1200, 800)
        QApplication.processEvents()
        window.apply_responsive_layout()
        event = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier)
        QApplication.sendEvent(window.tiles["coach"], event)
        keyboard_opens = window.sheet_card is not None and window.sheet_card.key == "coach"
        print(f"{'PASS' if keyboard_opens else 'FAIL'} quick-start tile opens from the keyboard")
        if not keyboard_opens:
            raise SystemExit("quick-start tile isn't keyboard accessible")
        window.close_sheet()

        window.toast.pop("<b>untrusted notification</b>")
        escaped = "&lt;b&gt;" in window.toast.text() and "<b>untrusted" not in window.toast.text()
        print(f"{'PASS' if escaped else 'FAIL'} notification text is escaped")
        if not escaped:
            raise SystemExit("notification markup was not escaped")
        window.toast.timer.stop()
    finally:
        window.close()
