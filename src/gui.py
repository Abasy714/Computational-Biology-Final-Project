import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import matplotlib

matplotlib.use("Agg")  # figures are drawn into the window by FigureCanvasTkAgg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from alleles import load_alleles, plot_simulation, simulate_alleles
from demography import simulate_demography
from wright_fisher import plot_fixed, wright_fisher

# one tab per part of the project: (field label, default value)
TABS = {
    "Fixed size": [("N", "100"), ("p0", "0.5"), ("generations", "200"), ("replicates", "10"), ("seed", "1")],
    "Alleles": [("N", "1000"), ("generations", "300"), ("alleles file", ""), ("replicates", "10"), ("seed", "1")],
    "Demes": [("demes file", ""), ("alleles file", ""), ("replicates", "10"), ("seed", "1")],
}


class App:
    def __init__(self, root):
        self.root = root
        self.result = None
        self.canvas = None
        root.title("evosim - Wright-Fisher simulator")

        # left side: input tabs, buttons and the text summary
        left = ttk.Frame(root, padding=8)
        left.pack(side="left", fill="y")
        self.tabs = ttk.Notebook(left)
        self.tabs.pack(fill="x")
        self.entries = {}
        for tab_name, fields in TABS.items():
            frame = ttk.Frame(self.tabs, padding=8)
            self.tabs.add(frame, text=tab_name)
            self.entries[tab_name] = {}
            for row, (label, default) in enumerate(fields):
                ttk.Label(frame, text=label).grid(row=row, column=0, sticky="w", pady=2)
                entry = ttk.Entry(frame, width=28)
                entry.insert(0, default)
                entry.grid(row=row, column=1, pady=2)
                self.entries[tab_name][label] = entry
                if label.endswith("file"):
                    ttk.Button(frame, text="...", width=3,
                               command=lambda e=entry: self.pick_file(e)).grid(row=row, column=2)

        ttk.Button(left, text="Run", command=self.run).pack(fill="x", pady=(8, 2))
        ttk.Button(left, text="Save CSV", command=self.save_csv).pack(fill="x", pady=2)
        self.summary = tk.Text(left, width=48, height=20, font=("Consolas", 9))
        self.summary.pack(fill="both", expand=True, pady=(8, 0))

        # right side: the plot
        self.plot_area = ttk.Frame(root)
        self.plot_area.pack(side="right", fill="both", expand=True)

    def pick_file(self, entry):
        path = filedialog.askopenfilename(filetypes=[("YAML files", "*.yaml *.yml"), ("All files", "*.*")])
        if path:
            entry.delete(0, "end")
            entry.insert(0, path)

    def value(self, tab_name, label):
        return self.entries[tab_name][label].get().strip()

    def simulate(self, tab_name):
        # read the fields of the open tab and run the matching function
        reps = int(self.value(tab_name, "replicates"))
        seed_text = self.value(tab_name, "seed")
        seed = int(seed_text) if seed_text else None
        if tab_name == "Fixed size":
            result = wright_fisher(N=int(self.value(tab_name, "N")), p0=float(self.value(tab_name, "p0")),
                                   generations=int(self.value(tab_name, "generations")),
                                   replicates=reps, seed=seed)
            return result, plot_fixed
        alleles_file = self.value(tab_name, "alleles file")
        if tab_name == "Alleles":
            if not alleles_file:
                raise ValueError("choose an alleles file")
            result = simulate_alleles(int(self.value(tab_name, "N")), int(self.value(tab_name, "generations")),
                                      load_alleles(alleles_file), replicates=reps, seed=seed)
            return result, plot_simulation
        demes_file = self.value(tab_name, "demes file")
        if not demes_file:
            raise ValueError("choose a demes file")
        alleles = load_alleles(alleles_file) if alleles_file else None
        return simulate_demography(demes_file, alleles, replicates=reps, seed=seed), plot_simulation

    def run(self):
        tab_name = self.tabs.tab(self.tabs.select(), "text")
        try:
            self.result, plot = self.simulate(tab_name)
        except Exception as error:
            messagebox.showerror("evosim", str(error))
            return
        self.summary.delete("1.0", "end")
        self.summary.insert("end", self.result.summary())
        # replace the old plot with the new one
        if self.canvas is not None:
            plt.close(self.canvas.figure)
            self.canvas.get_tk_widget().destroy()
        self.canvas = FigureCanvasTkAgg(plot(self.result), master=self.plot_area)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def save_csv(self):
        if self.result is None:
            messagebox.showinfo("evosim", "run a simulation first")
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV files", "*.csv")])
        if path:
            self.result.to_csv(path)


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
