# Run this yourself in a local PowerShell terminal. Input is hidden.
param([ValidateSet('Google','GNews')][string]$Provider='Google')
$ErrorActionPreference = 'Stop'
$filename = if ($Provider -eq 'GNews') {'gnews-key.xml'} else {'fact-check-key.xml'}
$keyPath = Join-Path (Join-Path $env:USERPROFILE '.newscheck') $filename
$keyFolder = Split-Path -Parent $keyPath
New-Item -ItemType Directory -Path $keyFolder -Force | Out-Null
$factCheckKey = Read-Host "Paste the $Provider API key (hidden)" -AsSecureString
if ($factCheckKey.Length -eq 0) { throw 'No key entered.' }
$factCheckKey | Export-Clixml -LiteralPath $keyPath
$factCheckKey.Dispose()
Write-Host 'Saved with Windows user encryption, outside the project. The key was not printed.'
