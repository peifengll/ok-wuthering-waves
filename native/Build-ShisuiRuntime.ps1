param([string]$OutputDirectory = "$PSScriptRoot")

$ErrorActionPreference = 'Stop'
$compiler = 'C:/Windows/Microsoft.NET/Framework64/v4.0.30319/csc.exe'
if (-not (Test-Path -LiteralPath $compiler)) { throw '64-bit .NET Framework C# compiler was not found.' }
$output = [IO.Path]::GetFullPath($OutputDirectory)
New-Item -ItemType Directory -Path $output -Force | Out-Null
$executable = Join-Path $output 'shisui-runtime.exe'
$arguments = @('/nologo', '/platform:x64', '/target:winexe', '/optimize+',
    '/reference:System.Windows.Forms.dll', "/out:$executable")
$icon = [IO.Path]::GetFullPath("$PSScriptRoot/../icons/shisui.ico")
if (Test-Path -LiteralPath $icon) { $arguments += "/win32icon:$icon" }
$arguments += (Join-Path $PSScriptRoot 'ShisuiRuntime.cs')
& $compiler @arguments
if ($LASTEXITCODE -ne 0) { throw "Runtime host compilation failed: $LASTEXITCODE" }
Get-Item -LiteralPath $executable | Select-Object FullName, Length
