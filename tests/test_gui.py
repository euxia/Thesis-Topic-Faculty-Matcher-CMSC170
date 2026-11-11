"""Real Tk widgets, withdrawn windows, and asynchronous lifecycle checks."""

from threading import Event
import tempfile
import time
import tkinter as tk
import unittest
from unittest.mock import patch

from src.gui import MatcherApp
from src.model import build_model


class GuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.model = build_model(output_dir=cls.directory.name)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"Desktop Tk unavailable: {exc}")
        self.root.withdraw()
        self.callback_errors = []
        self.root.report_callback_exception = lambda *error: self.callback_errors.append(error)
        self.app = None

    def tearDown(self):
        if hasattr(self, "root"):
            if self.app is not None and not self.app.closed:
                self.app.close()
            elif self.app is None:
                self.root.destroy()
        self.assertEqual(getattr(self, "callback_errors", []), [])

    def wait_until(self, condition):
        deadline = time.monotonic() + 5
        while not condition() and time.monotonic() < deadline:
            self.root.update()
            time.sleep(.005)
        self.root.update()
        self.assertTrue(condition(), "GUI operation did not finish within five seconds")

    def start(self, factory=None):
        self.app = MatcherApp(self.root, model_factory=factory or (lambda: self.model))
        self.wait_until(lambda: not self.app.busy)

    def search(self, title):
        self.app.title_var.set(title)
        self.app.search()
        self.wait_until(lambda: not self.app.busy)

    def test_actual_queries_selection_clear_and_error_recovery(self):
        with patch.object(self.model.vectorizer, "fit", side_effect=AssertionError("GUI refit")):
            self.start()
            self.assertIs(self.app.model, self.model)
            self.assertFalse(self.app.find_button.instate(["disabled"]))
            for title in ("Papaya fruit maturity image classification",
                          "Gamified introductory programming platform",
                          "Community infrastructure location optimization"):
                self.search(title)
                self.assertTrue(self.app.results)
                self.assertIn("Matching terms:", self.app.details.get("1.0", "end"))
                for index in range(len(self.app.results)):
                    self.app.tree.selection_set(str(index))
                    self.app.show_details()
                    self.assertIn(self.app.results[index]["faculty_name"], self.app.details.get("1.0", "end"))
            self.search("Gamified introductory programming platform")
            self.assertIn("Synthetic training example", self.app.details.get("1.0", "end"))
            self.search("zxqvbrplm")
            self.assertEqual(self.app.tree.get_children(), ())
            self.assertIn("Insufficient evidence", self.app.status.get())
            with self.assertLogs(level="ERROR"):
                self.search("!!!")
            self.assertIn("Enter a thesis title", self.app.status.get())
            self.assertEqual(self.app.details.get("1.0", "end").strip(), "")
            self.search("Gamified introductory programming platform")
            self.app.clear_button.invoke()
            self.assertEqual(self.app.title_var.get(), "")
            self.assertEqual(self.app.tree.get_children(), ())
            self.assertEqual(self.app.details.get("1.0", "end").strip(), "")
            self.assertIs(self.app.model, self.model)
            self.root.geometry("900x700")
            self.root.update_idletasks()

    def test_loading_prevents_overlaps_and_close_ignores_late_result(self):
        release, started, finished = Event(), Event(), Event()

        def blocked_loader():
            started.set()
            release.wait(5)
            finished.set()
            return self.model

        self.app = MatcherApp(self.root, model_factory=blocked_loader)
        self.assertTrue(started.wait(2))
        self.assertTrue(self.app.busy)
        self.assertTrue(self.app.find_button.instate(["disabled"]))
        self.assertFalse(self.app._start_job("search", lambda: None))
        self.app.clear()
        self.assertTrue(self.app.busy)
        self.root.update_idletasks()
        self.app.close()
        release.set()
        self.assertTrue(finished.wait(2))
        self.assertTrue(self.app.closed)
        self.assertIsNone(self.app.poll_id)

    def test_startup_error_is_visible_and_search_stays_disabled(self):
        def fail():
            raise ValueError("fixture: dataset is missing")

        with self.assertLogs(level="ERROR"):
            self.start(fail)
        self.assertIn("Startup error", self.app.status.get())
        self.assertIn("dataset is missing", self.app.details.get("1.0", "end"))
        self.assertTrue(self.app.find_button.instate(["disabled"]))
        self.app.clear()
        self.assertIn("Model unavailable", self.app.status.get())
