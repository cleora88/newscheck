"""Load the optional key from the environment or a Windows user-encrypted file."""
import os
import subprocess
from pathlib import Path


def fact_check_key():
    return _load_key('FACT_CHECK_API_KEY', 'fact-check-key.xml')


def gnews_key():
    return _load_key('GNEWS_API_KEY', 'gnews-key.xml')


def _load_key(environment_variable, filename):
    value=os.environ.get(environment_variable)
    if value: return value.strip()
    if os.name!='nt' or not (Path.home()/'.newscheck'/filename).exists():
        return None
    command=r'''$p=Join-Path $env:USERPROFILE '.newscheck\fact-check-key.xml';
    $s=Import-Clixml -LiteralPath $p;
    $b=[Runtime.InteropServices.Marshal]::SecureStringToBSTR($s);
    try { [Console]::Write([Runtime.InteropServices.Marshal]::PtrToStringBSTR($b)) }
    finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($b); $s.Dispose() }'''
    command = command.replace('fact-check-key.xml', filename)
    result=subprocess.run(['powershell.exe','-NoProfile','-Command',command],
                          capture_output=True,text=True,timeout=15)
    if result.returncode: raise RuntimeError('Cannot decrypt the locally saved API key for this Windows user')
    return result.stdout.strip() or None
