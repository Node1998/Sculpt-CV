"""Entry point: python -m maskforge.app [--checkpoint path/to/sam2.pt]"""
import argparse
import logging
import sys


def main() -> int:
    parser = argparse.ArgumentParser(prog="maskforge")
    parser.add_argument("--checkpoint", default="models/sam2.1_hiera_small.pt",
                        help="Path to SAM 2 checkpoint (falls back to GrabCut "
                             "if missing).")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    from PySide6.QtWidgets import QApplication
    from maskforge.ui.main_window import MainWindow

    app = QApplication(sys.argv)
    win = MainWindow(checkpoint=args.checkpoint)
    win.resize(1280, 800)
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
