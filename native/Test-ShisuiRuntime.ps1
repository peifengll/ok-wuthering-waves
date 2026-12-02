param([string]$HostPath = "$PSScriptRoot/shisui-runtime.exe")

$ErrorActionPreference = 'Stop'
$projectRoot = [IO.Path]::GetFullPath("$PSScriptRoot/..")
$hostExecutable = [IO.Path]::GetFullPath($HostPath)
if (-not (Test-Path -LiteralPath $hostExecutable)) {
    throw 'The runtime host has not been built; run native/Build-ShisuiRuntime.ps1 first.'
}
$artifactRoot = Join-Path $projectRoot 'build/shisui'
New-Item -ItemType Directory -Path $artifactRoot -Force | Out-Null
$probePath = Join-Path $artifactRoot 'host-probe.json'
if (Test-Path -LiteralPath $probePath) { Remove-Item -LiteralPath $probePath }
$environmentNames = @('SHISUI_HOST_NO_DIALOG', 'SHISUI_PYTHON_EXE', 'SHISUI_PROBE_OUTPUT',
    'PYAPPIFY_PID', 'PYAPPIFY_APP_JSON_PATH', 'PYTHONHOME', 'PYTHONEXECUTABLE', '__PYVENV_LAUNCHER__')
$savedEnvironment = @{}
foreach ($name in $environmentNames) { $savedEnvironment[$name] = [Environment]::GetEnvironmentVariable($name) }
try {
    $env:SHISUI_HOST_NO_DIALOG = '1'
    $env:PYAPPIFY_PID = $null
    $env:PYAPPIFY_APP_JSON_PATH = $null
    $env:SHISUI_PYTHON_EXE = Join-Path $projectRoot '.venv/Scripts/pythonw.exe'
    $code = @'
import ctypes,json,os,sys,time
import ok,cv2
buf=ctypes.create_unicode_buffer(32768)
ctypes.windll.kernel32.GetModuleFileNameW(None,buf,len(buf))
appid=ctypes.c_wchar_p()
hr=ctypes.windll.shell32.GetCurrentProcessExplicitAppUserModelID(ctypes.byref(appid))
data=dict(pid=os.getpid(),image=buf.value,app_id=appid.value if hr==0 else None,executable=sys.executable,prefix=sys.prefix,base_prefix=sys.base_prefix,cwd=os.getcwd(),argv=sys.argv,ok=ok.__file__,cv2=cv2.__file__)
if hr==0: ctypes.windll.ole32.CoTaskMemFree(ctypes.cast(appid,ctypes.c_void_p))
with open(sys.argv[1]+'.tmp','w',encoding='utf-8') as f: json.dump(data,f,ensure_ascii=False)
os.replace(sys.argv[1]+'.tmp',sys.argv[1])
time.sleep(3)
'@
    $arguments = '-c "' + $code.Replace('"', '\"') + '" "' + $probePath + '" "argument with spaces" "中文参数"'
    $process = Start-Process -FilePath $hostExecutable -ArgumentList $arguments -WorkingDirectory $projectRoot -WindowStyle Hidden -PassThru
    $deadline = [DateTime]::UtcNow.AddSeconds(15)
    while (-not (Test-Path -LiteralPath $probePath)) {
        if ($process.HasExited -or [DateTime]::UtcNow -gt $deadline) {
            throw 'The in-process import probe did not produce its JSON evidence.'
        }
        Start-Sleep -Milliseconds 100
    }
    $probe = Get-Content -LiteralPath $probePath -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($probe.pid -ne $process.Id) { throw 'Python executed in a different process.' }
    if ([IO.Path]::GetFileName($probe.image) -ne 'shisui-runtime.exe') { throw 'The native process has the wrong image name.' }
    if ($probe.app_id -ne 'Shisui.Desktop') { throw 'The Windows AppUserModelID is not Shisui.Desktop.' }
    if ($probe.executable -ne [IO.Path]::GetFullPath($env:SHISUI_PYTHON_EXE)) { throw 'Python executable identity does not match the selected runtime.' }
    if ($probe.prefix -ne (Join-Path $projectRoot '.venv')) { throw "Wrong Python prefix: $($probe.prefix)" }
    foreach ($module in @($probe.ok, $probe.cv2)) {
        if (-not $module.StartsWith([IO.Path]::GetFullPath((Join-Path $projectRoot '.venv/Lib/site-packages')), [StringComparison]::OrdinalIgnoreCase)) {
            throw "An import escaped the selected venv: $module"
        }
    }
    if ($probe.cwd -ne $projectRoot) { throw 'The host changed the caller working directory.' }
    if ($probe.argv[2] -ne 'argument with spaces' -or $probe.argv[3] -ne '中文参数') { throw 'Python arguments were not preserved.' }
    $children = @(Get-CimInstance Win32_Process -Filter "ParentProcessId=$($process.Id)")
    if ($children.Count) { throw "The host spawned child processes: $($children.Name -join ', ')" }
    $process.WaitForExit()
    if ($process.ExitCode -ne 0) { throw "Import probe exited $($process.ExitCode)." }
    $exit = Start-Process -FilePath $hostExecutable -ArgumentList '-c "import sys;sys.exit(7)"' -WindowStyle Hidden -PassThru
    $exit.WaitForExit()
    if ($exit.ExitCode -ne 7) { throw "Python exit code was not retained: $($exit.ExitCode)" }
    foreach ($badRuntime in @((Join-Path $artifactRoot 'no-such-python.exe'), '   ')) {
        $env:SHISUI_PYTHON_EXE = $badRuntime
        $missing = Start-Process -FilePath $hostExecutable -ArgumentList '-c "pass"' -WindowStyle Hidden -PassThru
        $missing.WaitForExit()
        if ($missing.ExitCode -eq 0) { throw 'An invalid explicit runtime silently fell back to another interpreter.' }
    }
    $env:SHISUI_PYTHON_EXE = Join-Path $projectRoot '.venv/Scripts/pythonw.exe'
    $moduleOutput = Join-Path $artifactRoot 'module-output.json'
    $module = Start-Process -FilePath $hostExecutable -ArgumentList ('-m json.tool "' + $probePath + '" "' + $moduleOutput + '"') -WindowStyle Hidden -PassThru
    $module.WaitForExit()
    if ($module.ExitCode -ne 0 -or -not (Test-Path -LiteralPath $moduleOutput)) { throw 'The -m diagnostic failed.' }
    $fixture = Join-Path $artifactRoot 'fixture-working'
    $fixtureNative = Join-Path $fixture 'native'
    New-Item -ItemType Directory -Path $fixtureNative -Force | Out-Null
    $fixtureExe = Join-Path $fixtureNative 'shisui-runtime.exe'
    Copy-Item -LiteralPath $hostExecutable -Destination $fixtureExe -Force
    @'
import json,os,sys
with open(os.environ['SHISUI_PROBE_OUTPUT'],'w',encoding='utf-8') as f:
    json.dump(dict(argv=sys.argv,cwd=os.getcwd(),prefix=sys.prefix),f)
'@ | Set-Content -LiteralPath (Join-Path $fixture 'main.py') -Encoding UTF8
    $env:SHISUI_PROBE_OUTPUT = Join-Path $artifactRoot 'default-entry.json'
    $default = Start-Process -FilePath $fixtureExe -WorkingDirectory $artifactRoot -WindowStyle Hidden -PassThru
    $default.WaitForExit()
    $entry = Get-Content -LiteralPath $env:SHISUI_PROBE_OUTPUT -Raw | ConvertFrom-Json
    if ($default.ExitCode -ne 0 -or $entry.argv[0] -ne (Join-Path $fixture 'main.py') -or $entry.cwd -ne $artifactRoot) { throw 'The default entry or caller CWD changed.' }
    $application = Start-Process -FilePath $fixtureExe -ArgumentList '-t 2 "app argument"' -WindowStyle Hidden -PassThru
    $application.WaitForExit()
    $entry = Get-Content -LiteralPath $env:SHISUI_PROBE_OUTPUT -Raw | ConvertFrom-Json
    if ($application.ExitCode -ne 0 -or ($entry.argv[1..3] -join '|') -ne '-t|2|app argument') { throw 'Application arguments were not passed to main.py.' }
    $env:PYAPPIFY_PID = '123456'
    $launcher = Start-Process -FilePath $fixtureExe -ArgumentList '-c start --update-method manual' -WindowStyle Hidden -PassThru
    $launcher.WaitForExit()
    $entry = Get-Content -LiteralPath $env:SHISUI_PROBE_OUTPUT -Raw | ConvertFrom-Json
    if ($launcher.ExitCode -ne 0 -or ($entry.argv[1..4] -join '|') -ne '-c|start|--update-method|manual') { throw 'Launcher -c start was interpreted as Python code.' }
    $env:PYAPPIFY_PID = $null
    $env:PYTHONHOME = Join-Path $artifactRoot 'foreign-python-home'
    $env:PYTHONEXECUTABLE = 'C:/foreign/python.exe'
    $env:__PYVENV_LAUNCHER__ = 'C:/foreign/python.exe'
    $polluted = Start-Process -FilePath $fixtureExe -ArgumentList '-c "import os,sys;sys.exit(0 if sys.prefix==os.path.dirname(os.path.dirname(os.environ[''SHISUI_PYTHON_EXE''])) else 9)"' -WindowStyle Hidden -PassThru
    $polluted.WaitForExit()
    if ($polluted.ExitCode -ne 0) { throw 'Foreign Python environment variables overrode the chosen venv.' }
    foreach ($name in @('PYTHONHOME','PYTHONEXECUTABLE','__PYVENV_LAUNCHER__')) { [Environment]::SetEnvironmentVariable($name, $null) }
    Set-Content -LiteralPath (Join-Path $fixture 'logs') -Value 'A file deliberately blocks log directory creation.'
    $blockedLog = Start-Process -FilePath $fixtureExe -ArgumentList '-c "import sys;sys.exit(7)"' -WindowStyle Hidden -PassThru
    $blockedLog.WaitForExit()
    if ($blockedLog.ExitCode -ne 7) { throw 'A log write failure changed the Python exit code.' }
    $probe | ConvertTo-Json -Depth 4
    Write-Output 'PASS: same PID, AUMID, ok/cv2 from venv, CWD, Unicode arguments, no child, -c/-m, default entry, app/launcher arguments, strict override, environment isolation, exit code despite log failure.'
} finally {
    foreach ($name in $environmentNames) { [Environment]::SetEnvironmentVariable($name, $savedEnvironment[$name]) }
}
