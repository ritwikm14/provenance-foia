# Keeps the display on (which also blocks Modern Standby) while a process is running.
# Usage:  powershell -File stay_awake_while.ps1 -Match "eval_retrieval|eval_support"
# Nothing is changed in the power settings; the request ends when this script exits.
param([Parameter(Mandatory = $true)][string]$Match)

Add-Type -Namespace Native -Name Power -MemberDefinition @'
[System.Runtime.InteropServices.DllImport("kernel32.dll")]
public static extern uint SetThreadExecutionState(uint esFlags);
'@
$ES_CONTINUOUS = [uint32]2147483648      # 0x80000000
$ES_SYSTEM_REQUIRED = [uint32]1
$ES_DISPLAY_REQUIRED = [uint32]2

[Native.Power]::SetThreadExecutionState($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED -bor $ES_DISPLAY_REQUIRED) | Out-Null
try {
    while (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match $Match }) {
        Start-Sleep -Seconds 30
    }
} finally {
    [Native.Power]::SetThreadExecutionState($ES_CONTINUOUS) | Out-Null
}
"process finished; display may sleep again"
