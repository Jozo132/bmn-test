[CmdletBinding()]
param(
    [string]$Configuration = "Release",
    [string]$BuildDir = "build",
    [string]$OutputDir = "automation-runs",
    [string]$RunLabel = "full-deck-probe",
    [switch]$SkipBuild,
    [switch]$SkipTests,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ProbeArgs
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot = Split-Path -Parent $scriptDir

function Resolve-RepoPath {
    param([Parameter(Mandatory = $true)][string]$Path)

    if ([System.IO.Path]::IsPathRooted($Path)) {
        return $Path
    }

    return Join-Path $repoRoot $Path
}

function Invoke-CheckedCommand {
    param(
        [Parameter(Mandatory = $true)][string]$Description,
        [Parameter(Mandatory = $true)][scriptblock]$Command
    )

    Write-Host "==> $Description"
    & $Command
    if ($LASTEXITCODE -ne 0) {
        throw "$Description failed with exit code $LASTEXITCODE"
    }
}

function Get-OptionalCommandOutput {
    param(
        [Parameter(Mandatory = $true)][string]$FilePath,
        [Parameter(Mandatory = $true)][string[]]$ArgumentList
    )

    if (-not (Get-Command $FilePath -ErrorAction SilentlyContinue)) {
        return $null
    }

    $output = & $FilePath @ArgumentList 2>$null
    if ($LASTEXITCODE -ne 0) {
        return $null
    }

    return ($output | Out-String).Trim()
}

function Format-SummaryMatches {
    param(
        [Parameter(Mandatory = $true)][string[]]$AllLines,
        [Parameter(Mandatory = $true)]$Matches,
        [Parameter(Mandatory = $true)][int]$PostContextLineCount
    )

    $selectedLineNumbers = New-Object System.Collections.Generic.HashSet[int]
    $matchedLineNumbers = New-Object System.Collections.Generic.HashSet[int]
    foreach ($match in $Matches) {
        $null = $matchedLineNumbers.Add($match.LineNumber)
        $startLine = [Math]::Max(1, $match.LineNumber)
        $endLine = [Math]::Min($AllLines.Count, $match.LineNumber + $PostContextLineCount)
        for ($lineNumber = $startLine; $lineNumber -le $endLine; ++$lineNumber) {
            $null = $selectedLineNumbers.Add($lineNumber)
        }
    }

    $lines = New-Object System.Collections.Generic.List[string]
    $previousLineNumber = 0
    foreach ($lineNumber in ($selectedLineNumbers | Sort-Object)) {
        if ($previousLineNumber -gt 0 -and $lineNumber -gt ($previousLineNumber + 1)) {
            $lines.Add("")
        }
        $prefix = if ($matchedLineNumbers.Contains($lineNumber)) { "> " } else { "  " }
        $lines.Add($prefix + $AllLines[$lineNumber - 1])
        $previousLineNumber = $lineNumber
    }

    return $lines
}

function Find-PreviousRunBundle {
    param(
        [Parameter(Mandatory = $true)][string]$OutputDirPath,
        [Parameter(Mandatory = $true)][string]$RunLabel,
        [Parameter(Mandatory = $true)][string]$CurrentRunBundleDir
    )

    return Get-ChildItem -Path $OutputDirPath -Directory -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -like ("{0}-*" -f $RunLabel) -and $_.FullName -ne $CurrentRunBundleDir } |
        Sort-Object Name -Descending |
        Select-Object -First 1
}

function Get-PlaintextDiff {
    param(
        [Parameter(Mandatory = $true)][string]$ReferencePath,
        [Parameter(Mandatory = $true)][string]$DifferencePath,
        [Parameter(Mandatory = $true)][string]$SectionLabel
    )

    if (Get-Command git -ErrorAction SilentlyContinue) {
        $output = & git --no-pager diff --no-index --no-color --unified=3 -- $ReferencePath $DifferencePath 2>$null
        if ($LASTEXITCODE -gt 1) {
            throw "Unable to diff $SectionLabel"
        }
        $text = ($output | Out-String).TrimEnd()
        if ($text) {
            return $text
        }
        return "No changes detected."
    }

    $referenceLines = if (Test-Path $ReferencePath) { Get-Content -Path $ReferencePath } else { @() }
    $differenceLines = if (Test-Path $DifferencePath) { Get-Content -Path $DifferencePath } else { @() }
    $diff = Compare-Object -ReferenceObject $referenceLines -DifferenceObject $differenceLines
    if (-not $diff) {
        return "No changes detected."
    }
    return ($diff | Out-String).TrimEnd()
}

function Get-SummaryTextFromLog {
    param(
        [Parameter(Mandatory = $true)][string]$LogPath,
        [Parameter(Mandatory = $true)][string[]]$SummaryPatterns,
        [Parameter(Mandatory = $true)][int]$PostContextLineCount
    )

    $logLines = Get-Content -Path $LogPath
    $summaryMatches = $logLines | Select-String -Pattern $SummaryPatterns
    if (-not $summaryMatches) {
        return "No summary matches found in $LogPath`r`n"
    }

    return ((Format-SummaryMatches -AllLines $logLines -Matches $summaryMatches -PostContextLineCount $PostContextLineCount) -join [Environment]::NewLine)
}

$buildDirPath = Resolve-RepoPath $BuildDir
$outputDirPath = Resolve-RepoPath $OutputDir
$null = New-Item -ItemType Directory -Path $outputDirPath -Force

if (-not $ProbeArgs -or $ProbeArgs.Count -eq 0) {
    $ProbeArgs = @(
        "--max-module-depth", "3",
        "--max-module-cards", "16",
        "--cycle-search-depth", "192",
        "--cycle-beam-width", "1024",
        "--cycle-branch-factor", "32",
        "--cycle-top-k", "10",
        "--cycle-swing-limit", "26",
        "--exact-top-k", "10",
        "--exact-target-full-balanced-deck",
        "--pickup-order", "play",
        "--no-eigen"
    )
}

if (-not $SkipBuild) {
    Invoke-CheckedCommand "Building $Configuration binary" {
        cmake --build $buildDirPath --config $Configuration
    }
}

if (-not $SkipTests) {
    Invoke-CheckedCommand "Running regression harness" {
        ctest --test-dir $buildDirPath -C $Configuration --output-on-failure
    }
}

$exeCandidates = @(
    (Join-Path $buildDirPath $Configuration "bmn_mtc_demo.exe"),
    (Join-Path $buildDirPath "bmn_mtc_demo.exe")
)
$exePath = $exeCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $exePath) {
    throw "Unable to locate bmn_mtc_demo.exe under $buildDirPath"
}

$timestamp = Get-Date -Format "yyyyMMdd-HHmmss"
$safeRunLabel = ($RunLabel -replace '[^A-Za-z0-9._-]', '-')
$runBundleDir = Join-Path $outputDirPath ("{0}-{1}" -f $safeRunLabel, $timestamp)
$null = New-Item -ItemType Directory -Path $runBundleDir -Force
$fullLogPath = Join-Path $runBundleDir "full.log"
$summaryPath = Join-Path $runBundleDir "summary.log"
$metadataPath = Join-Path $runBundleDir "metadata.txt"
$probeArgsPath = Join-Path $runBundleDir "probe-args.txt"
$deltaPath = Join-Path $runBundleDir "delta.log"

$gitHead = Get-OptionalCommandOutput -FilePath "git" -ArgumentList @("rev-parse", "HEAD")
$gitBranch = Get-OptionalCommandOutput -FilePath "git" -ArgumentList @("rev-parse", "--abbrev-ref", "HEAD")
$gitStatus = Get-OptionalCommandOutput -FilePath "git" -ArgumentList @("status", "--short")

$metadataLines = @(
    "timestamp=$timestamp",
    "run_label=$safeRunLabel",
    "configuration=$Configuration",
    "build_dir=$buildDirPath",
    "output_dir=$outputDirPath",
    "run_bundle_dir=$runBundleDir",
    "executable=$exePath"
)
if ($gitHead) {
    $metadataLines += "git_head=$gitHead"
}
if ($gitBranch) {
    $metadataLines += "git_branch=$gitBranch"
}
$previousBundle = Find-PreviousRunBundle -OutputDirPath $outputDirPath -RunLabel $safeRunLabel -CurrentRunBundleDir $runBundleDir
if ($previousBundle) {
    $metadataLines += "previous_run_bundle=$($previousBundle.FullName)"
}
Set-Content -Path $metadataPath -Value ($metadataLines -join [Environment]::NewLine)
Set-Content -Path $probeArgsPath -Value (($ProbeArgs | ForEach-Object { $_ }) -join [Environment]::NewLine)
if ($gitStatus) {
    Add-Content -Path $metadataPath -Value ([Environment]::NewLine + "git_status:`r`n$gitStatus")
}

Write-Host "==> Running wide full-deck probe"
Write-Host "    executable: $exePath"
Write-Host "    bundle:     $runBundleDir"
Write-Host "    log:        $fullLogPath"
& $exePath @ProbeArgs *> $fullLogPath
if ($LASTEXITCODE -ne 0) {
    throw "Wide full-deck probe failed with exit code $LASTEXITCODE. See $fullLogPath"
}

$summaryPatterns = @(
    "^  Targeted full balanced deck:",
    "closest so far:",
    "candidate #1 piece-cards=",
    "candidate #2 piece-cards=",
    "candidate #3 piece-cards=",
    "KPI leader:",
    "exact P1 deck:",
    "exact P2 deck:",
    "Failed concrete-sketch cycle trace:",
    "^\s+[0-9]+\. module=",
    "sibling family comparison:",
    "slot-key comparison:",
    "module substitution comparison:",
    "comparison against pruned bad family:",
    "exact status:"
)
$summaryPostContextLineCount = 8

$summaryText = Get-SummaryTextFromLog -LogPath $fullLogPath -SummaryPatterns $summaryPatterns -PostContextLineCount $summaryPostContextLineCount

Set-Content -Path $summaryPath -Value $summaryText -NoNewline

$deltaLines = New-Object System.Collections.Generic.List[string]
if ($previousBundle) {
    $previousFullLogPath = Join-Path $previousBundle.FullName "full.log"
    $previousProbeArgsPath = Join-Path $previousBundle.FullName "probe-args.txt"
    $previousSummaryText = Get-SummaryTextFromLog -LogPath $previousFullLogPath -SummaryPatterns $summaryPatterns -PostContextLineCount $summaryPostContextLineCount
    $previousRenderedSummaryPath = [System.IO.Path]::GetTempFileName()
    Set-Content -Path $previousRenderedSummaryPath -Value $previousSummaryText -NoNewline
    $deltaLines.Add("previous_bundle=$($previousBundle.FullName)")
    $deltaLines.Add("")
    $deltaLines.Add("summary_diff:")
    try {
        $deltaLines.Add((Get-PlaintextDiff -ReferencePath $previousRenderedSummaryPath -DifferencePath $summaryPath -SectionLabel "summary logs"))
    } finally {
        Remove-Item -Path $previousRenderedSummaryPath -Force -ErrorAction SilentlyContinue
    }
    $deltaLines.Add("")
    $deltaLines.Add("probe_args_diff:")
    $deltaLines.Add((Get-PlaintextDiff -ReferencePath $previousProbeArgsPath -DifferencePath $probeArgsPath -SectionLabel "probe args"))
} else {
    $deltaLines.Add("No previous run bundle found for label '$safeRunLabel'.")
}
$deltaText = $deltaLines -join [Environment]::NewLine
Set-Content -Path $deltaPath -Value $deltaText -NoNewline

Write-Host "==> Summary excerpt"
Write-Output $summaryText
Write-Host "==> Delta from previous bundle"
Write-Output $deltaText
Write-Host "==> Probe args saved to $probeArgsPath"
Write-Host "==> Metadata saved to $metadataPath"
Write-Host "==> Summary saved to $summaryPath"
Write-Host "==> Delta saved to $deltaPath"
