"""
Numerical Calculator (GUI) - Bisection & False Position
Run:  python bisection_calculator.py        (no extra libraries needed)
"""
import math
import ast
import operator
import tkinter as tk
from tkinter import ttk, messagebox


# ============================================================ the methods
_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}
_UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_MATH_NAMES = {name: getattr(math, name) for name in dir(math) if not name.startswith("_")}


def make_function(text):
    """Create a safe function for expressions containing x and supported math names."""
    text = text.strip().replace("^", "**")
    if not text:
        raise ValueError("Enter a function.")
    tree = ast.parse(text, mode="eval")

    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if node.id != "x" and node.id not in _MATH_NAMES:
                raise ValueError(f"Unknown name: {node.id}")
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _MATH_NAMES:
                raise ValueError("Unsupported function.")
            if node.keywords:
                raise ValueError("Keyword arguments are not allowed.")
        elif isinstance(node, (ast.Expression, ast.Constant, ast.BinOp, ast.UnaryOp,
                               ast.Load, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow,
                               ast.Mod, ast.UAdd, ast.USub)):
            continue
        else:
            raise ValueError("Unsupported expression.")

    def evaluate(node, x):
        if isinstance(node, ast.Expression):
            return evaluate(node.body, x)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)):
                return node.value
            raise ValueError("Only numbers and math expressions are allowed.")
        if isinstance(node, ast.Name):
            if node.id == "x":
                return x
            if node.id in _MATH_NAMES:
                return _MATH_NAMES[node.id]
            raise ValueError(f"Unknown name: {node.id}")
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
            left = evaluate(node.left, x)
            right = evaluate(node.right, x)
            return _BINARY_OPERATORS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
            return _UNARY_OPERATORS[type(node.op)](evaluate(node.operand, x))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id not in _MATH_NAMES or node.keywords:
                raise ValueError(f"Unknown or unsupported function: {node.func.id}")
            args = [evaluate(arg, x) for arg in node.args]
            return _MATH_NAMES[node.func.id](*args)
        raise ValueError("Unsupported expression.")

    def function(x):
        value = evaluate(tree, x)
        if not math.isfinite(value):
            raise ValueError("The function returned NaN or Infinity.")
        return value

    return function


def check_interval(f, a, b):
    """Convergence condition (both methods): f(a)*f(b) < 0.  Returns (ok, message)."""
    fa, fb = f(a), f(b)
    if fa == 0:
        return True, f"OK: f(a) = 0, so a = {a:g} is an exact root."
    if fb == 0:
        return True, f"OK: f(b) = 0, so b = {b:g} is an exact root."
    if fa * fb >= 0:
        return False, f"FAILED: f(a)*f(b) = {fa * fb:.4g} is not < 0, no root guaranteed in [a, b]."
    return True, f"OK: f(a)*f(b) < 0  (f(a) = {fa:.4g}, f(b) = {fb:.4g}), a root exists."


def bisection(f, a, b, eps, max_iter=100):
    """Returns (root, table, messages). Row = (n, a, b, c, f(c), |c - c_prev|)."""
    ok, msg = check_interval(f, a, b)
    msgs, table = [msg], []
    if not ok:
        return None, table, msgs
    fa, fb = f(a), f(b)
    if fa == 0:
        return a, table, msgs
    if fb == 0:
        return b, table, msgs
    msgs.append(f"Iterations needed: n >= log((b-a)/eps) / log 2 = "
                f"{math.ceil(math.log((b - a) / eps) / math.log(2))}")
    fa, c_prev = fa, None
    for n in range(1, max_iter + 1):
        c = (a + b) / 2                         # midpoint
        fc = f(c)
        err = abs(c - c_prev) if c_prev is not None else None
        table.append((n, a, b, c, fc, err))
        if fc == 0:
            msgs.append(f"Stopped at iteration {n}: f(c) = 0")
            return c, table, msgs
        if err is not None and err <= eps:      # stopping rule
            msgs.append(f"Stopped at iteration {n}: |c_n - c_(n-1)| <= {eps}")
            return c, table, msgs
        if fa * fc < 0:                         # root in [a, c]
            b = c
        else:                                   # root in [c, b]
            a, fa = c, fc
        c_prev = c
    msgs.append("Maximum iterations reached.")
    return c, table, msgs


def false_position(f, a, b, eps, max_iter=100):
    """Returns (root, table, messages). Row = (n, a, b, xs, f(xs), |xs - xs_prev|)."""
    ok, msg = check_interval(f, a, b)
    msgs, table = [msg], []
    if not ok:
        return None, table, msgs
    fa, fb, xs_prev = f(a), f(b), None
    if fa == 0:
        return a, table, msgs
    if fb == 0:
        return b, table, msgs
    for n in range(1, max_iter + 1):
        if fb == fa:
            msgs.append("Stopped: f(a) and f(b) have equal values.")
            return None, table, msgs
        xs = (a * fb - b * fa) / (fb - fa)      # where the line (a,f(a))-(b,f(b)) hits x-axis
        fxs = f(xs)
        err = abs(xs - xs_prev) if xs_prev is not None else None
        table.append((n, a, b, xs, fxs, err))
        if fxs == 0:
            msgs.append(f"Stopped at iteration {n}: f(x_s) = 0")
            return xs, table, msgs
        if err is not None and err <= eps:
            msgs.append(f"Stopped at iteration {n}: |x_n - x_(n-1)| <= {eps}")
            return xs, table, msgs
        if fa * fxs < 0:                        # root in [a, xs]
            b, fb = xs, fxs
        else:                                   # root in [xs, b]
            a, fa = xs, fxs
        xs_prev = xs
    msgs.append("Maximum iterations reached.")
    return xs, table, msgs


# every method: function, name of the 4th table column, ready example
METHODS = {
    "Bisection": (bisection, "c",
                  {"f(x) =": "x^3 - x - 2", "a =": "1", "b =": "2", "Tolerance =": "0.001"}),
    "False Position": (false_position, "x_s",
                       {"f(x) =": "exp(x) - 3*x^2", "a =": "0.5", "b =": "1", "Tolerance =": "0.00001"}),
}

# ============================================================== the GUI
BG, CARD, DARK, BLUE = "#eef2f9", "#ffffff", "#1f3a5f", "#2f6fdb"
GOOD, BAD = "#1b7f3b", "#c62828"


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Numerical Calculator")
        self.geometry("900x700")
        self.configure(bg=BG)
        self._style()

        # header
        head = tk.Frame(self, bg=DARK)
        head.pack(fill="x")
        tk.Label(head, text="Numerical Calculator", bg=DARK, fg="white",
                 font=("Segoe UI", 18, "bold")).pack(side="left", padx=18, pady=12)
        tk.Label(head, text="Root finding  f(x) = 0", bg=DARK, fg="#b8c7e0",
                 font=("Segoe UI", 10)).pack(side="left")

        # input card
        card = tk.Frame(self, bg=CARD, highlightbackground="#d5dcea", highlightthickness=1)
        card.pack(fill="x", padx=16, pady=(14, 8))
        ttk.Label(card, text="Method", style="Card.TLabel").grid(row=0, column=0, padx=14, pady=(12, 4), sticky="w")
        self.method = ttk.Combobox(card, values=list(METHODS), state="readonly", width=24)
        self.method.current(0)
        self.method.grid(row=1, column=0, padx=14, pady=(0, 10), sticky="w")
        self.method.bind("<<ComboboxSelected>>", lambda e: self.load_example())

        self.entries = {}
        fields = ["f(x) =", "a =", "b =", "Tolerance =", "Decimals ="]
        widths = [28, 8, 8, 10, 8]
        for i, (label, w) in enumerate(zip(fields, widths), start=1):
            ttk.Label(card, text=label, style="Card.TLabel").grid(row=0, column=i, padx=8, pady=(12, 4), sticky="w")
            e = ttk.Entry(card, width=w, font=("Consolas", 11))
            e.grid(row=1, column=i, padx=8, pady=(0, 10), sticky="w")
            self.entries[label] = e
        self.entries["Decimals ="].insert(0, "4")

        btns = tk.Frame(card, bg=CARD)
        btns.grid(row=2, column=0, columnspan=6, sticky="w", padx=14, pady=(0, 12))
        ttk.Button(btns, text="Solve", style="Accent.TButton", command=self.solve).pack(side="left")
        ttk.Button(btns, text="Load example", command=self.load_example).pack(side="left", padx=8)
        self.bind("<Return>", lambda e: self.solve())

        # result
        self.answer = tk.Label(self, text="Enter a problem and press Solve", bg=BG, fg=DARK,
                               font=("Segoe UI", 15, "bold"), anchor="w")
        self.answer.pack(fill="x", padx=18, pady=(4, 2))

        # steps table
        self.cols = ("n", "a", "b", "c", "f(c)", "|error|")
        box = tk.Frame(self, bg=BG)
        box.pack(fill="both", expand=True, padx=16, pady=4)
        self.tree = ttk.Treeview(box, columns=self.cols, show="headings", height=10)
        for c in self.cols:
            self.tree.column(c, width=120, anchor="center")
        sb = ttk.Scrollbar(box, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.tree.tag_configure("odd", background="#f3f7ff")
        self.tree.tag_configure("last", background="#d9f2e0")

        # convergence notes
        self.notes = tk.Text(self, height=5, state="disabled", bg=CARD, relief="flat",
                             font=("Consolas", 10), highlightbackground="#d5dcea", highlightthickness=1)
        self.notes.pack(fill="x", padx=16, pady=(6, 14))
        self.notes.tag_configure("ok", foreground=GOOD)
        self.notes.tag_configure("bad", foreground=BAD)

        self.load_example()

    def _style(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure("Card.TLabel", background=CARD, font=("Segoe UI", 10, "bold"), foreground=DARK)
        s.configure("TButton", font=("Segoe UI", 10), padding=6)
        s.configure("Accent.TButton", background=BLUE, foreground="white", font=("Segoe UI", 10, "bold"))
        s.map("Accent.TButton", background=[("active", "#1f55b3")])
        s.configure("Treeview", rowheight=26, font=("Consolas", 10), background=CARD, fieldbackground=CARD)
        s.configure("Treeview.Heading", font=("Segoe UI", 10, "bold"), background=DARK, foreground="white")

    def load_example(self):
        name = self.method.get()
        for label, value in METHODS[name][2].items():
            self.entries[label].delete(0, "end")
            self.entries[label].insert(0, value)
        self.clear_output()

    def clear_output(self):
        self.tree.delete(*self.tree.get_children())
        self.answer.config(text="Enter a problem and press Solve", fg=DARK)
        self.notes.config(state="normal")
        self.notes.delete("1.0", "end")
        self.notes.config(state="disabled")

    def solve(self):
        name = self.method.get()
        method, col4, _ = METHODS[name]
        try:
            f = make_function(self.entries["f(x) ="].get())
            a = float(self.entries["a ="].get())
            b = float(self.entries["b ="].get())
            eps = float(self.entries["Tolerance ="].get())
            d = int(self.entries["Decimals ="].get())
            if a >= b or eps <= 0:
                raise ValueError("need a < b and tolerance > 0")
            if d < 0 or d > 12:
                raise ValueError("Decimals must be between 0 and 12")
            if not all(math.isfinite(value) for value in (a, b, eps)):
                raise ValueError("a, b, and tolerance must be finite numbers")
            root, table, msgs = method(f, a, b, eps)
        except Exception as ex:
            self.clear_output()
            messagebox.showerror("Input error", f"Please check your input.\n({ex})")
            return

        self.clear_output()
        heads = ("n", "a", "b", col4, f"f({col4})", "|error|")
        for c, h in zip(self.cols, heads):
            self.tree.heading(c, text=h)
        for i, row in enumerate(table):
            tag = "last" if i == len(table) - 1 and root is not None else ("odd" if i % 2 else "")
            self.tree.insert("", "end", tags=(tag,), values=[row[0]] + [
                "" if v is None else f"{v:.{d}f}" for v in row[1:]])
        if root is None:
            self.answer.config(text="No root found in this interval", fg=BAD)
        else:
            self.answer.config(text=f"{name}:   Root \u2248 {root:.{d}f}   ({len(table)} iterations)", fg=GOOD)
        self.notes.config(state="normal")
        for m in msgs:
            self.notes.insert("end", m + "\n", "bad" if m.startswith("FAILED") else "ok" if m.startswith("OK") else None)
        self.notes.config(state="disabled")


if __name__ == "__main__":
    App().mainloop()
