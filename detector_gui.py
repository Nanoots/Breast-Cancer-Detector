'''
Breast Cancer Detector - Desktop GUI
Uses the NeuralNetwork class exported in model.py to classify a tumor
as Benign or Malignant from 7 mean cell-nuclei measurements.
'''
import queue
import threading
import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext

from ai_diagnosis import DISCLAIMER, diagnose, report_to_text
from model import NeuralNetwork

try:
    from plots import DatasetStats, SizePanel
    PLOTS_AVAILABLE = True
except Exception as import_error:  # matplotlib/pandas missing or CSV unreadable
    PLOTS_AVAILABLE = False
    PLOTS_ERROR = import_error

FIELDS = [
    ("radius_mean", "Radius (mean)"),
    ("texture_mean", "Texture (mean)"),
    ("perimeter_mean", "Perimeter (mean)"),
    ("area_mean", "Area (mean)"),
    ("smoothness_mean", "Smoothness (mean)"),
    ("compactness_mean", "Compactness (mean)"),
    ("concavity_mean", "Concavity (mean)"),
    ("concave_points_mean", "Concave points (mean)"),
    ("symmetry_mean", "Symmetry (mean)"),
    ("fractal_dimension_mean", "Fractal dimension (mean)"),
]

THRESHOLD = 0.5


class DetectorApp(tk.Tk):

    def __init__(self):
        super().__init__()
        self.title("Breast Cancer Detector")
        self.minsize(880, 640)

        self.model = NeuralNetwork()
        self.entries = {}
        self.panel = None
        self.last_case = None
        self.diagnosis_queue = queue.Queue()
        self.diagnosis_id = 0  # bumped to ignore a request that is still running

        self.columnconfigure(1, weight=1)
        self.rowconfigure(3, weight=1)

        self._build_form()
        self._build_result_area()
        self._build_buttons()
        self._build_diagnosis_area()
        self._build_panel()

    def _build_panel(self):
        '''Plots on the right-hand side: how big this tumour is compared
        with the benign and malignant cases in breast-cancer.csv.'''
        container = ttk.Frame(self, padding=(0, 16, 16, 16))
        container.grid(row=0, column=1, rowspan=4, sticky="nsew")

        if not PLOTS_AVAILABLE:
            message = ("Plots unavailable: {}\n\n"
                       "Install them with:\n"
                       "pip install matplotlib pandas").format(PLOTS_ERROR)
            ttk.Label(container, wraplength=280, foreground="#c0392b", text=message) \
                .pack(fill="both", expand=True)
            return

        try:
            stats = DatasetStats()
        except Exception as e:
            ttk.Label(container, wraplength=280, foreground="#c0392b",
                      text="Could not read breast-cancer.csv: {}".format(e)) \
                .pack(fill="both", expand=True)
            return

        self.panel = SizePanel(container, stats)
        self.panel.pack(fill="both", expand=True)

    def _build_form(self):
        form = ttk.Frame(self, padding=16)
        form.grid(row=0, column=0, sticky="nsew")

        ttk.Label(form, text="Enter cell nuclei measurements", font=("Segoe UI", 12, "bold")) \
            .grid(row=0, column=0, columnspan=2, pady=(0, 12), sticky="w")

        for i, (key, label) in enumerate(FIELDS, start=1):
            ttk.Label(form, text=label + ":").grid(row=i, column=0, sticky="w", pady=4, padx=(0, 8))
            entry = ttk.Entry(form, width=20)
            entry.grid(row=i, column=1, pady=4)
            self.entries[key] = entry

    def _build_result_area(self):
        result_frame = ttk.Frame(self, padding=(16, 0, 16, 16))
        result_frame.grid(row=1, column=0, sticky="nsew")

        self.result_var = tk.StringVar(value="Awaiting input")
        self.result_label = ttk.Label(
            result_frame, textvariable=self.result_var,
            font=("Segoe UI", 13, "bold"), anchor="center"
        )
        self.result_label.pack(fill="x", pady=(4, 4))

        self.probability_var = tk.StringVar(value="")
        ttk.Label(result_frame, textvariable=self.probability_var, anchor="center") \
            .pack(fill="x")

    def _build_buttons(self):
        button_frame = ttk.Frame(self, padding=(16, 0, 16, 16))
        button_frame.grid(row=2, column=0, sticky="nsew")

        ttk.Button(button_frame, text="Predict", command=self.predict).pack(side="left", expand=True, fill="x", padx=(0, 4))
        ttk.Button(button_frame, text="Clear", command=self.clear).pack(side="left", expand=True, fill="x", padx=(4, 0))

    def _build_diagnosis_area(self):
        frame = ttk.Frame(self, padding=(16, 0, 16, 16))
        frame.grid(row=3, column=0, sticky="nsew")

        self.diagnosis_button = ttk.Button(frame, text="Suggest diagnosis (AI)",
                                           command=self.suggest_diagnosis, state="disabled")
        self.diagnosis_button.pack(fill="x", pady=(0, 6))

        self.diagnosis_text = scrolledtext.ScrolledText(frame, width=44, height=12, wrap="word",
                                                        font=("Segoe UI", 9), state="disabled")
        self.diagnosis_text.pack(fill="both", expand=True)

        ttk.Label(frame, text=DISCLAIMER, wraplength=320, foreground="#7f8c8d") \
            .pack(fill="x", pady=(6, 0))

    def _set_diagnosis_text(self, text):
        self.diagnosis_text.configure(state="normal")
        self.diagnosis_text.delete("1.0", tk.END)
        self.diagnosis_text.insert(tk.END, text)
        self.diagnosis_text.configure(state="disabled")

    def _reset_diagnosis(self, button_state):
        self.diagnosis_id += 1
        self._set_diagnosis_text("")
        self.diagnosis_button.configure(state=button_state)

    def suggest_diagnosis(self):
        inputs, probability = self.last_case
        stats = self.panel.stats if self.panel is not None else None

        self._reset_diagnosis("disabled")
        self._set_diagnosis_text("Requesting a suggestion...")
        self.diagnosis_started = False
        threading.Thread(target=self._run_diagnosis,
                         args=(self.diagnosis_id, inputs, probability, stats),
                         daemon=True).start()
        self.after(100, self._poll_diagnosis, self.diagnosis_id)

    def _run_diagnosis(self, request_id, inputs, probability, stats):
        '''Runs on a worker thread: Tk is only touched from _poll_diagnosis.'''
        try:
            report = diagnose(FIELDS, inputs, probability, THRESHOLD, stats)
            self.diagnosis_queue.put((request_id, "text", report_to_text(report)))
            self.diagnosis_queue.put((request_id, "done", None))
        except Exception as e:
            self.diagnosis_queue.put((request_id, "error", "Unexpected error: {}".format(e)))

    def _poll_diagnosis(self, request_id):
        if request_id != self.diagnosis_id:
            return

        while not self.diagnosis_queue.empty():
            source_id, kind, payload = self.diagnosis_queue.get()
            if source_id != request_id:
                continue
            if kind == "text":
                if not self.diagnosis_started:
                    self.diagnosis_started = True
                    self._set_diagnosis_text("")
                self.diagnosis_text.configure(state="normal")
                self.diagnosis_text.insert(tk.END, payload)
                self.diagnosis_text.configure(state="disabled")
            else:
                if kind == "error":
                    self._set_diagnosis_text(payload)
                self.diagnosis_button.configure(state="normal")
                return

        self.after(100, self._poll_diagnosis, request_id)

    def _read_inputs(self):
        values = []
        for key, label in FIELDS:
            raw = self.entries[key].get().strip()
            if raw == "":
                raise ValueError(f"'{label}' is empty.")
            try:
                values.append(float(raw))
            except ValueError:
                raise ValueError(f"'{label}' must be a number.")
        return values

    def predict(self):
        try:
            inputs = self._read_inputs()
        except ValueError as e:
            messagebox.showerror("Invalid input", str(e))
            return

        probability = self.model.calculate_outputs(inputs)[0]
        is_malignant = probability >= THRESHOLD

        self.result_var.set("MALIGNANT" if is_malignant else "BENIGN")
        self.result_label.configure(foreground="#c0392b" if is_malignant else "#27ae60")
        self.probability_var.set(f"Estimated probability of malignancy: {probability:.2%}")

        if self.panel is not None:
            self.panel.update_sample(inputs, probability)

        self.last_case = (inputs, probability)
        self._reset_diagnosis("normal")

    def clear(self):
        for entry in self.entries.values():
            entry.delete(0, tk.END)
        self.result_var.set("Awaiting input")
        self.result_label.configure(foreground="")
        self.probability_var.set("")

        if self.panel is not None:
            self.panel.clear_sample()

        self.last_case = None
        self._reset_diagnosis("disabled")


if __name__ == "__main__":
    app = DetectorApp()
    app.mainloop()
