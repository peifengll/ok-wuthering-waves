using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using System.Windows.Forms;

[assembly: AssemblyTitle("鸣潮拾穗")]
[assembly: AssemblyProduct("鸣潮拾穗")]
[assembly: AssemblyDescription("Shisui desktop runtime")]
[assembly: AssemblyVersion("1.0.0.0")]

// CPython is loaded into this process. No interpreter subprocess is started.
internal static class ShisuiRuntime
{
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern IntPtr LoadLibraryEx(string path, IntPtr reserved, uint flags);
    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern IntPtr GetProcAddress(IntPtr module, string name);
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern IntPtr AddDllDirectory(string path);
    [DllImport("shell32.dll", CharSet = CharSet.Unicode)]
    private static extern int SetCurrentProcessExplicitAppUserModelID(string appId);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate void SetProgramName(IntPtr value);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int PythonMain(int argc, IntPtr argv);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate IntPtr GetVersion();

    private static string ApplicationRoot()
    {
        DirectoryInfo directory = new DirectoryInfo(AppDomain.CurrentDomain.BaseDirectory);
        for (int depth = 0; directory != null && depth < 8; depth++, directory = directory.Parent)
            if (File.Exists(Path.Combine(directory.FullName, "main.py"))) return directory.FullName;
        return Directory.GetCurrentDirectory();
    }

    private static string InterpreterIn(string directory)
    {
        foreach (string name in new string[] { "pythonw.exe", "python.exe" })
        {
            string candidate = Path.Combine(directory, name);
            if (File.Exists(candidate)) return Path.GetFullPath(candidate);
        }
        throw new FileNotFoundException("指定的 Python 目录中没有解释器：" + directory);
    }

    private static string FindPython(string root)
    {
        string configured = Environment.GetEnvironmentVariable("SHISUI_PYTHON_EXE");
        if (configured != null)
        {
            if (String.IsNullOrWhiteSpace(configured)) throw new ArgumentException("SHISUI_PYTHON_EXE 已设置，但内容为空白。");
            string full = Path.GetFullPath(configured);
            if (!File.Exists(full)) throw new FileNotFoundException("SHISUI_PYTHON_EXE 指向的解释器不存在：" + full);
            return full;
        }
        string appJson = Environment.GetEnvironmentVariable("PYAPPIFY_APP_JSON_PATH");
        if (!String.IsNullOrWhiteSpace(appJson))
            return InterpreterIn(Path.Combine(Path.GetDirectoryName(Path.GetFullPath(appJson)), "python"));
        string source = Path.Combine(root, ".venv", "Scripts");
        if (Directory.Exists(source)) return InterpreterIn(source);
        DirectoryInfo working = new DirectoryInfo(root);
        if (working.Name.Equals("working", StringComparison.OrdinalIgnoreCase) && working.Parent != null)
            return InterpreterIn(Path.Combine(working.Parent.FullName, "python"));
        throw new FileNotFoundException("找不到本应用的 Python 3.12。请配置 SHISUI_PYTHON_EXE，或先创建仓库 .venv。");
    }

    private static string FindPythonDll(string executable)
    {
        string pythonDirectory = Path.GetDirectoryName(executable);
        string adjacent = Path.Combine(pythonDirectory, "python312.dll");
        if (File.Exists(adjacent)) return adjacent;
        DirectoryInfo parent = Directory.GetParent(pythonDirectory);
        string cfg = parent == null ? "" : Path.Combine(parent.FullName, "pyvenv.cfg");
        if (File.Exists(cfg))
            foreach (string line in File.ReadAllLines(cfg))
            {
                string[] pair = line.Split(new char[] { '=' }, 2);
                if (pair.Length != 2 || !pair[0].Trim().Equals("home", StringComparison.OrdinalIgnoreCase)) continue;
                string home = pair[1].Trim().Trim('"');
                if (!Path.IsPathRooted(home)) home = Path.Combine(parent.FullName, home);
                string dll = Path.GetFullPath(Path.Combine(home, "python312.dll"));
                if (File.Exists(dll)) return dll;
                throw new FileNotFoundException("pyvenv.cfg 的 home 中没有 Python 3.12 DLL：" + dll);
            }
        throw new FileNotFoundException("所选解释器没有可确定的 python312.dll：" + executable);
    }

    private static Delegate Function(IntPtr module, string name, Type type)
    {
        IntPtr pointer = GetProcAddress(module, name);
        if (pointer == IntPtr.Zero) throw new Win32Exception(Marshal.GetLastWin32Error(), "Python DLL 缺少函数：" + name);
        return Marshal.GetDelegateForFunctionPointer(pointer, type);
    }

    private static string WriteError(string root, string message)
    {
        string directory = Path.Combine(root, "logs");
        Directory.CreateDirectory(directory);
        string path = Path.Combine(directory, "shisui-runtime.log");
        File.AppendAllText(path, DateTime.Now.ToString("o") + " " + message + Environment.NewLine, new UTF8Encoding(false));
        return path;
    }

    [STAThread]
    private static int Main(string[] arguments)
    {
        string root = ApplicationRoot();
        List<IntPtr> strings = new List<IntPtr>();
        IntPtr argv = IntPtr.Zero;
        try
        {
            if (!Environment.Is64BitProcess) throw new InvalidOperationException("此入口仅支持 64 位 Windows。");
            Marshal.ThrowExceptionForHR(SetCurrentProcessExplicitAppUserModelID("Shisui.Desktop"));
            string python = FindPython(root);
            string dll = FindPythonDll(python);
            string dllDirectory = Path.GetDirectoryName(dll);
            if (AddDllDirectory(dllDirectory) == IntPtr.Zero) throw new Win32Exception(Marshal.GetLastWin32Error());
            string extensionDirectory = Path.Combine(dllDirectory, "DLLs");
            if (Directory.Exists(extensionDirectory) && AddDllDirectory(extensionDirectory) == IntPtr.Zero)
                throw new Win32Exception(Marshal.GetLastWin32Error());
            IntPtr module = LoadLibraryEx(dll, IntPtr.Zero, 0x00001100);
            if (module == IntPtr.Zero) throw new Win32Exception(Marshal.GetLastWin32Error(), "无法加载 Python DLL：" + dll);
            GetVersion version = (GetVersion)Function(module, "Py_GetVersion", typeof(GetVersion));
            if (!Marshal.PtrToStringAnsi(version()).StartsWith("3.12.")) throw new InvalidOperationException("需要 Python 3.12。");
            // Foreign environment variables must not redirect the chosen venv.
            foreach (string name in new string[] { "PYTHONHOME", "PYTHONEXECUTABLE", "__PYVENV_LAUNCHER__" })
                Environment.SetEnvironmentVariable(name, null);
            List<string> values = new List<string>();
            values.Add(python);
            bool launcherContext = !String.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable("PYAPPIFY_PID"));
            bool diagnostic = !launcherContext && arguments.Length > 0 &&
                Array.IndexOf(new string[] { "-c", "-m", "-V", "--version", "-h", "--help" }, arguments[0]) >= 0;
            if (!diagnostic)
            {
                string main = Path.Combine(root, "main.py");
                if (!File.Exists(main)) throw new FileNotFoundException("找不到应用入口：" + main);
                values.Add(main);
            }
            values.AddRange(arguments);
            argv = Marshal.AllocHGlobal(IntPtr.Size * (values.Count + 1));
            for (int index = 0; index < values.Count; index++)
            {
                IntPtr value = Marshal.StringToHGlobalUni(values[index]);
                strings.Add(value);
                Marshal.WriteIntPtr(argv, index * IntPtr.Size, value);
            }
            Marshal.WriteIntPtr(argv, values.Count * IntPtr.Size, IntPtr.Zero);
            SetProgramName setName = (SetProgramName)Function(module, "Py_SetProgramName", typeof(SetProgramName));
            PythonMain mainFunction = (PythonMain)Function(module, "Py_Main", typeof(PythonMain));
            setName(strings[0]);
            int exitCode = mainFunction(values.Count, argv);
            if (exitCode != 0)
                try { WriteError(root, "Python 运行结束，退出码：" + exitCode); } catch { }
            // Keep the Python DLL loaded until OS process teardown.
            return exitCode;
        }
        catch (Exception error)
        {
            string detail = "鸣潮拾穗运行时启动失败：" + error.Message;
            string log = "";
            try { log = WriteError(root, detail + Environment.NewLine + error); } catch { }
            if (Environment.GetEnvironmentVariable("SHISUI_HOST_NO_DIALOG") != "1")
                MessageBox.Show(detail + (log.Length == 0 ? "" : "\n日志：" + log), "鸣潮拾穗", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 120;
        }
        finally
        {
            // Py_Main may change argv slots, so free only our saved pointers.
            foreach (IntPtr value in strings) Marshal.FreeHGlobal(value);
            if (argv != IntPtr.Zero) Marshal.FreeHGlobal(argv);
        }
    }
}
