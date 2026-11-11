"""Tkinter presentation; background work never reads or updates widgets."""

import logging
from queue import Empty, Queue
from threading import Thread
import tkinter as tk
from tkinter import ttk
from tkinter.scrolledtext import ScrolledText

from .model import build_model


class MatcherApp:
    def __init__(self, root, model_factory=build_model):
        self.root = root
        self.model = None
        self.results = []
        self.messages = Queue()
        self.busy = False
        self.closed = False
        self.poll_id = None
        self.model_factory = model_factory
        root.title("Thesis Topic–Faculty Matcher")
        root.geometry("1120x800")
        root.minsize(800, 650)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self._build_widgets()
        self._start_job("load", self.model_factory)
        self.poll_id = root.after(40, self._poll)

    def _build_widgets(self):
        style = ttk.Style(self.root)
        if "vista" in style.theme_names() and style.theme_use() != "vista":
            style.theme_use("vista")
        style.configure("Heading.TLabel", font=("Segoe UI", 20, "bold"))
        style.configure("Subheading.TLabel", font=("Segoe UI", 10))
        style.configure("Treeview", rowheight=32, font=("Segoe UI", 10))
        outer = ttk.Frame(self.root, padding=24)
        outer.pack(fill="both", expand=True)
        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(6, weight=1)
        ttk.Label(outer, text="Find a faculty research match", style="Heading.TLabel").grid(row=0, column=0, sticky="w")
        self.subtitle = ttk.Label(outer, text="Describe your thesis idea to explore faculty and the research behind each match.",
                                  style="Subheading.TLabel", wraplength=950)
        self.subtitle.grid(row=1, column=0, sticky="w", pady=(5, 20))
        form = ttk.LabelFrame(outer, text="Your thesis topic", padding=14)
        form.grid(row=2, column=0, sticky="ew")
        form.columnconfigure(0, weight=1)
        ttk.Label(form, text="Thesis title (required)").grid(row=0, column=0, sticky="w")
        self.title_var = tk.StringVar()
        self.title_entry = ttk.Entry(form, textvariable=self.title_var, font=("Segoe UI", 11))
        self.title_entry.grid(row=1, column=0, sticky="ew", pady=(5, 12))
        self.title_entry.bind("<Return>", lambda event: self.search())
        ttk.Label(form, text="Description (optional — methods, application, or 1–3 sentences)").grid(row=2, column=0, sticky="w")
        self.description = ScrolledText(form, height=3, wrap="word", font=("Segoe UI", 10), relief="solid", borderwidth=1)
        self.description.grid(row=3, column=0, sticky="ew", pady=(5, 10))
        buttons = ttk.Frame(form)
        buttons.grid(row=4, column=0, sticky="w")
        self.find_button = ttk.Button(buttons, text="Find Faculty", command=self.search)
        self.find_button.pack(side="left")
        self.clear_button = ttk.Button(buttons, text="Clear", command=self.clear)
        self.clear_button.pack(side="left", padx=(10, 0))
        status_frame = ttk.Frame(outer)
        status_frame.grid(row=3, column=0, sticky="ew", pady=(12, 8))
        status_frame.columnconfigure(0, weight=1)
        self.status = tk.StringVar(value="Loading dataset and preparing model…")
        self.status_label = ttk.Label(status_frame, textvariable=self.status, wraplength=820)
        self.status_label.grid(row=0, column=0, sticky="w")
        self.progress = ttk.Progressbar(status_frame, mode="indeterminate", length=110)
        self.progress.grid(row=0, column=1, sticky="e", padx=(10, 0))
        self.tree = ttk.Treeview(outer, columns=("rank", "name", "score"), show="headings", height=3, selectmode="browse")
        for column, title, width in (("rank", "Rank", 60), ("name", "Faculty", 550), ("score", "Relative match score", 180)):
            self.tree.heading(column, text=title)
            self.tree.column(column, width=width, minwidth=50, stretch=column == "name")
        self.tree.grid(row=4, column=0, sticky="ew")
        self.tree.bind("<<TreeviewSelect>>", self.show_details)
        ttk.Label(outer, text="Match details · select a faculty member to inspect the evidence").grid(row=5, column=0, sticky="w", pady=(12, 6))
        self.details = ScrolledText(outer, height=10, wrap="word", font=("Segoe UI", 10), relief="solid", borderwidth=1)
        self.details.grid(row=6, column=0, sticky="nsew")
        self.details.configure(state="disabled")
        self.footer = ttk.Label(outer, text="Scores describe relative research overlap, not adviser availability or suitability. Contact faculty to confirm interest and availability.",
                                wraplength=980)
        self.footer.grid(row=7, column=0, sticky="w", pady=(12, 0))
        outer.bind("<Configure>", self._resize_labels)
        self.title_entry.focus_set()

    def _resize_labels(self, event):
        available = max(180, event.width - 48)
        self.subtitle.configure(wraplength=available)
        self.footer.configure(wraplength=available)
        self.status_label.configure(wraplength=max(180, available - 130))

    def _start_job(self, kind, operation):
        if self.closed or self.busy:
            return False
        self.busy = True
        self.find_button.state(["disabled"])
        self.clear_button.state(["disabled"])
        self.title_entry.state(["disabled"])
        self.description.configure(state="disabled")
        self.progress.start(12)

        def worker():
            try:
                self.messages.put((kind, operation(), None))
            except Exception as exc:
                logging.exception("Matcher %s failed", kind)
                self.messages.put((kind, None, str(exc) or type(exc).__name__))

        Thread(target=worker, name=f"matcher-{kind}", daemon=True).start()
        return True

    def _poll(self):
        self.poll_id = None
        if self.closed:
            return
        try:
            kind, payload, error = self.messages.get_nowait()
        except Empty:
            pass
        else:
            self.busy = False
            self.progress.stop()
            self.progress["value"] = 0
            self.clear_button.state(["!disabled"])
            self.title_entry.state(["!disabled"])
            self.description.configure(state="normal")
            if error:
                self._reset_results()
                self.status.set(f"{'Startup' if kind == 'load' else 'Search'} error: {error}")
                if kind == "load":
                    self._set_details("The dataset could not be loaded. Resolve the reported issue, then restart the application.\n\n" + error)
            elif kind == "load":
                self.model = payload
                self.status.set(f"Ready · {len(payload.faculty)} faculty · {len(payload.documents)} training documents")
            else:
                self.display_result(payload)
            if self.model is not None:
                self.find_button.state(["!disabled"])
        if not self.closed:
            self.poll_id = self.root.after(40, self._poll)

    def search(self):
        if self.closed or self.busy or self.model is None:
            return
        title = self.title_var.get()
        description = self.description.get("1.0", "end-1c")
        self._reset_results()
        self.status.set("Searching faculty research…")
        self._start_job("search", lambda: self.model.recommend(title, description))

    def _reset_results(self):
        self.results = []
        self.tree.delete(*self.tree.get_children())
        self._set_details("")

    def clear(self):
        if self.closed or self.busy:
            return
        self.title_var.set("")
        self.description.delete("1.0", "end")
        self._reset_results()
        self.status.set("Ready for a new thesis topic." if self.model else "Model unavailable. Resolve the startup error and restart.")
        self.title_entry.focus_set()

    def display_result(self, result):
        self._reset_results()
        if result["status"] != "matched":
            self.status.set(result["message"])
            self._set_details("No recommendation has sufficient shared vocabulary. Try naming the research method, subject, and application area.")
            return
        self.results = result["ranking"][:3]
        for rank, item in enumerate(self.results, 1):
            self.tree.insert("", "end", iid=str(rank - 1), values=(rank, item["faculty_name"], f"{item['score']:.1%}"))
        self.status.set(f"{len(self.results)} supported faculty match{'es' if len(self.results) != 1 else ''} · select a row for evidence")
        if self.results:
            self.tree.selection_set("0")
            self.tree.focus("0")
            self.show_details()

    def _set_details(self, text):
        self.details.configure(state="normal")
        self.details.delete("1.0", "end")
        self.details.insert("1.0", text)
        self.details.configure(state="disabled")

    def show_details(self, event=None):
        selection = self.tree.selection()
        if not selection or not self.results:
            return
        item = self.results[int(selection[0])]
        terms = ", ".join(term["display"] for term in item["matching_terms"])
        lines = [item["faculty_name"], f"Relative match score: {item['score']:.1%}", "", f"Matching terms: {terms}", "", "Supporting documents"]
        for number, doc in enumerate(item["supporting_documents"], 1):
            provenance = "Synthetic training example (not a published paper)" if doc["is_synthetic"] else "User-supplied publication listing"
            lines.extend(["", f"{number}. {doc['title']}", f"   {provenance}",
                          f"   Document similarity: {doc['similarity']:.1%}",
                          f"   Source: {doc['source_name'] or 'Not supplied'}",
                          f"   URL: {doc['source_url'] or 'Direct source link unavailable'}"])
            if doc["publication_year"]:
                lines.append(f"   Year as supplied: {doc['publication_year']}")
            if doc["excerpt_is_truncated"]:
                lines.append("   Text includes a truncated excerpt, not a complete abstract.")
            if doc["quality_notes"]:
                lines.append(f"   Data note: {doc['quality_notes']}")
        self._set_details("\n".join(lines))

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.poll_id is not None:
            self.root.after_cancel(self.poll_id)
            self.poll_id = None
        self.progress.stop()
        self.root.destroy()
