from __future__ import annotations

from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from tkinter import StringVar, Tk, filedialog, ttk
from tkinter.scrolledtext import ScrolledText

from ..core.workflow import ExportWorkflow


class ExporterApp:
    def __init__(self, root: Tk) -> None:
        self.root = root
        root.title(string="RE File Hash Exporter")
        root.geometry(newGeometry="760x480")
        self.source = StringVar(master=root)
        self.output = StringVar(
            master=root,
            value="./config.toml",
        )
        self.merge = StringVar(master=root)
        self.events: Queue[str | None] = Queue()
        self.controls: list[ttk.Widget] = []

        panel = ttk.Frame(
            master=root,
            padding=12,
        )
        panel.pack(
            fill="both",
            expand=True,
        )
        panel.columnconfigure(
            index=1,
            weight=1,
        )
        fields = (
            ("Executable (.exe)", self.source, "Browse .exe…", self._choose_source),
            ("Output config", self.output, "Save as…", self._choose_output),
            ("Merge config (optional)", self.merge, "Browse…", self._choose_merge),
        )
        for row, (label, variable, caption, choose) in enumerate(iterable=fields):
            ttk.Label(
                master=panel,
                text=label,
            ).grid(
                row=row,
                column=0,
                sticky="w",
            )
            entry = ttk.Entry(
                master=panel,
                textvariable=variable,
            )
            entry.grid(
                row=row,
                column=1,
                sticky="ew",
                padx=8,
                pady=4,
            )
            browse = ttk.Button(
                master=panel,
                text=caption,
                command=choose,
            )
            browse.grid(
                row=row,
                column=2,
                sticky="ew",
            )
            self.controls.extend((entry, browse))

        run = ttk.Button(
            master=panel,
            text="Extract and export config.toml",
            command=self._run,
        )
        run.grid(
            row=3,
            column=1,
            sticky="w",
            padx=8,
            pady=(8, 14),
        )
        self.controls.append(run)
        ttk.Label(
            master=panel,
            text="Log",
        ).grid(
            row=4,
            column=0,
            sticky="w",
        )
        self.log = ScrolledText(
            master=panel,
            wrap="word",
            state="disabled",
            height=8,
        )
        self.log.grid(
            row=5,
            column=0,
            columnspan=3,
            sticky="nsew",
            pady=(3, 0),
        )
        panel.rowconfigure(
            index=5,
            weight=1,
        )

    def _choose_source(self) -> None:
        path = filedialog.askopenfilename(
            parent=self.root,
            filetypes=[("Executable", "*.exe")],
        )
        if path:
            self.source.set(value=path)

    def _choose_output(self) -> None:
        output = Path(self.output.get() or "config.toml")
        path = filedialog.asksaveasfilename(
            parent=self.root,
            initialdir=output.parent,
            initialfile=output.name,
            defaultextension=".toml",
            filetypes=[("TOML config", "*.toml")],
        )
        if path:
            self.output.set(value=path)

    def _choose_merge(self) -> None:
        path = filedialog.askopenfilename(
            parent=self.root,
            filetypes=[("TOML config", "*.toml")],
        )
        if path:
            self.merge.set(value=path)

    def _append_log(self, message: str) -> None:
        self.log.configure(state="normal")
        self.log.insert(
            index="end",
            chars=message + "\n",
        )
        self.log.see(index="end")
        self.log.configure(state="disabled")

    def _run(self) -> None:
        source = self.source.get().strip()
        output = self.output.get().strip()
        merge = self.merge.get().strip()
        if not source or not output:
            self._append_log(
                message="Select an executable (.exe) and an output config."
            )
            return
        for control in self.controls:
            control.state(statespec=["disabled"])

        def extract() -> None:
            try:
                ExportWorkflow.run_binary_export(
                    source_path=Path(source),
                    output_path=Path(output),
                    merge_config_path=Path(merge) if merge else None,
                    progress=self.events.put,
                )
            except Exception as error:
                self.events.put(item=f"Extraction failed: {error}")
            finally:
                self.events.put(item=None)

        Thread(
            target=extract,
            daemon=True,
        ).start()
        self.root.after(
            ms=50,
            func=self._poll,
        )

    def _poll(self) -> None:
        while True:
            try:
                message = self.events.get_nowait()
            except Empty:
                self.root.after(
                    ms=50,
                    func=self._poll,
                )
                return
            if message is None:
                for control in self.controls:
                    control.state(statespec=["!disabled"])
                return
            self._append_log(message=message)


def run_app() -> None:
    root = Tk()
    ExporterApp(root=root)
    root.mainloop()
