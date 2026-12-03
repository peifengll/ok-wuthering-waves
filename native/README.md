# Shisui runtime host

`shisui-runtime.exe` is a small x64 .NET Framework Windows application that
loads CPython 3.12 into its own process. It does not launch a Python process.
The executable has the 鸣潮拾穗 product name and sets the initial process
AppUserModelID to `Shisui.Desktop`. A library can subsequently change that
process-wide ID, so check it again after the full GUI initializes.

From the project root, rebuild and run the non-GUI verification:

```powershell
./native/Build-ShisuiRuntime.ps1
./native/Test-ShisuiRuntime.ps1
```

The build uses the Windows x64 .NET Framework `csc.exe`, embeds
`icons/shisui.ico` when available, and writes `native/shisui-runtime.exe`.
Use `-OutputDirectory ./build/shisui` for an ignored temporary build instead.
Verification uses diagnostic commands and a separate fake `main.py` under
ignored `build/shisui`; it does not start the application's GUI or game.

Python selection is deliberately independent of `PATH`, in this order:

1. Explicit `SHISUI_PYTHON_EXE`. A missing or whitespace path fails; it never
   silently falls back to another interpreter.
2. `<parent of PYAPPIFY_APP_JSON_PATH>/python/pythonw.exe`, or `python.exe`
   in the same managed directory. This is the official PyAppify layout.
3. The source application's `.venv/Scripts/pythonw.exe`, or `python.exe`
   in that same venv.
4. For an installed executable under `working/native`, the sibling
   `../python` managed directory, even when no launcher environment is present.

The DLL must be `python312.dll` adjacent to that interpreter, or in the exact
`home` named by its `pyvenv.cfg`. No system-Python search is performed.
`Py_SetProgramName` receives the actual Python executable path so venv prefix
and site-packages discovery still work. Thus `sys.executable` names Python,
while the Windows process image remains `shisui-runtime.exe` with the same PID.
Foreign `PYTHONHOME`, `PYTHONEXECUTABLE`, and `__PYVENV_LAUNCHER__` values are
cleared before initialization; the launcher-provided `PYTHONPATH` is retained.

With a nonempty `PYAPPIFY_PID`, the host always runs the application-root
`main.py` and forwards every original argument to it. In particular, the
launcher's `-c start` must not become Python code. Without launcher context,
`-c`, `-m`, `-V`, `--version`, `-h`, and `--help` are explicit Python diagnostic
entry points; all other arguments go to `main.py`. The caller's CWD and Python
exit code are preserved. Launch from the project root for normal source use;
the official launcher supplies its application's `working` directory as CWD.

Startup failures produce a Chinese dialog and an error in
`logs/shisui-runtime.log`. `SHISUI_HOST_NO_DIALOG=1` suppresses the dialog for
automation. Logging is best effort and cannot replace a Python exit code.

Implementation references: [CPython 3.12 embedding API](https://docs.python.org/3.12/c-api/init.html),
[Windows DLL loading](https://learn.microsoft.com/en-us/windows/win32/api/libloaderapi/nf-libloaderapi-loadlibraryexw),
and [PyAppify's managed paths](https://github.com/ok-oldking/pyappify/blob/v1.2.8/src-tauri/src/utils/path.rs).
