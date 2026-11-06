"""
How the window looks: one style sheet for every tab.

The Lab deck drew itself in its own colours; the Analysis and Inputs tabs were
left to Qt's defaults, and the window read as two programs. This is the Lab
deck's palette made into a style sheet the whole window is given, so a box,
a button and a heading look the same wherever they are.

Only what reads better is styled - group boxes, buttons, the bars - and the
fields are left to the platform, which draws them well and which a style
sheet only makes worse. A widget that styles itself (a Lab deck card, a
status pill) keeps its own look: a widget's own style sheet wins over this.

The one main action of a place is given ``objectName = "primary"`` (Run in
an analysis), and is drawn in the accent colour, so the eye finds it first.
"""
from __future__ import annotations

ACCENT = "#1aa392"          # the Lab deck's 'Running' teal
ACCENT_DARK = "#15897b"
BORDER = "#c9d1d8"
MUTED = "#8494a1"           # secondary text
INK = "#22313f"             # headings
PANEL = "#f7f9fa"           # button face
HOVER = "#eaf6f4"

SHEET = f"""
QGroupBox {{
    font-weight: 600;
    color: {INK};
    border: 1px solid {BORDER};
    border-radius: 6px;
    margin-top: 12px;
    padding-top: 4px;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 8px;
    padding: 0 4px;
}}
QGroupBox::indicator {{ width: 13px; height: 13px; }}

QPushButton {{
    padding: 4px 12px;
    border: 1px solid #b8c2cb;
    border-radius: 4px;
    background: {PANEL};
    color: {INK};
}}
QPushButton:hover {{ background: {HOVER}; border-color: {ACCENT}; }}
QPushButton:pressed {{ background: #d6ece8; }}
QPushButton:checked {{ background: #d6ece8; border-color: {ACCENT}; }}
QPushButton:disabled {{
    color: #a6afb6; background: #f1f3f4; border-color: #dde2e6;
}}
QPushButton[compact="true"] {{ padding: 2px 1px; }}
QPushButton#primary {{
    background: {ACCENT}; color: white; border-color: {ACCENT_DARK};
    font-weight: 600;
}}
QPushButton#primary:hover {{ background: {ACCENT_DARK}; }}
QPushButton#primary:disabled {{ background: #9fd6cf; border-color: #9fd6cf; }}

QToolButton {{
    padding: 2px 4px;
    border: 1px solid #b8c2cb;
    border-radius: 4px;
    background: {PANEL};
    color: {INK};
}}
QToolButton:hover {{ background: {HOVER}; border-color: {ACCENT}; }}
QToolButton:checked {{ background: #d6ece8; border-color: {ACCENT}; }}
QToolButton[popupMode="2"] {{ padding-right: 16px; }}
QToolButton::menu-indicator {{
    subcontrol-origin: padding; subcontrol-position: center right; right: 4px;
}}
/* the matplotlib toolbar keeps its flat icons */
QToolBar QToolButton {{
    border: none; background: transparent; padding: 2px;
}}
QToolBar QToolButton:hover {{ background: {HOVER}; border-radius: 3px; }}

QTabWidget::pane {{ border-top: 1px solid {BORDER}; }}
QTabBar::tab {{
    padding: 5px 14px;
    border: 1px solid transparent;
    border-bottom: 2px solid transparent;
    color: {MUTED};
}}
QTabBar::tab:selected {{
    color: {INK}; font-weight: 600; border-bottom: 2px solid {ACCENT};
}}
QTabBar::tab:hover:!selected {{ color: {INK}; background: {HOVER}; }}

QSplitter::handle {{ background: transparent; }}
QSplitter::handle:hover {{ background: #d6ece8; }}

QStatusBar {{ color: #4a5a66; border-top: 1px solid {BORDER}; }}
QToolTip {{
    color: {INK}; background: #ffffff; border: 1px solid {BORDER};
    padding: 4px;
}}
"""

