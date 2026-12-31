# Uses the installed voice the way other programs do. Run it with 64-bit and with 32-bit Windows PowerShell.
$ErrorActionPreference = 'Stop'
$bits = [IntPtr]::Size * 8
$root = Split-Path $PSScriptRoot
$sp = New-Object -ComObject SAPI.SpVoice
$token = $sp.GetVoices('Name=Kanti Tiny').Item(0)
if (-not $token) { throw 'Windows does not list the voice' }
"$bits bit: $($token.GetDescription()), $($token.GetAttribute('Vendor'))"
$sp.Voice = $token

Add-Type -TypeDefinition @'
public static class Fnv { public static uint Of(byte[] b) { uint h = 2166136261; foreach (byte x in b) h = unchecked((h ^ x) * 16777619); return h; } }
'@
function Say($text, $flags = 0) {
    $m = New-Object -ComObject SAPI.SpMemoryStream
    $m.Format.Type = 26 # 24 kHz, 16 bit, mono
    $sp.AudioOutputStream = $m
    [void]$sp.Speak($text, $flags)
    , [byte[]]$m.GetData()
}

$lines = Get-Content "$root\test\sentences.txt" -Encoding UTF8 | Where-Object { $_ }
$want = Get-Content "$root\test\expected.txt" | Where-Object { $_ }
for ($i = 0; $i -lt 50; $i++) {
    $pcm = Say $lines[$i] 16 # not XML
    $got = "$($i + 1) $($pcm.Length / 2) $([Fnv]::Of($pcm))"
    if ($got -ne $want[$i]) { throw "sentence $($i + 1): $got, not $($want[$i])" }
}
"$bits bit: 50 of 50 sentences match, sample for sample"

$line = 'Your build finished without any errors, and all of the tests passed.'
$n = (Say $line).Length
$sp.Rate = 10; $fast = $n / (Say $line).Length
$sp.Rate = -10; $slow = $n / (Say $line).Length
$sp.Rate = 0
"{0} bit: rate 10 is {1:n2} times, rate -10 is {2:n2} times" -f $bits, $fast, $slow
if ([math]::Abs($fast - 4) -gt 0.4 -or [math]::Abs($slow - 0.5) -gt 0.05) { throw 'the rate is wrong' }
$gap = (Say 'One.<silence msec="500"/> Two.' 8).Length - (Say 'One.' 8).Length - (Say 'Two.' 8).Length
if ($gap -ne 24000) { throw "a 500 ms silence is $gap bytes" }
foreach ($c in 33..126) {
    $x = [char]$c
    $xml = '<spell>' + [Security.SecurityElement]::Escape([string]$x) + '</spell>'
    if ((Say $xml 8).Length -lt 9600) { throw "the character $x is silent" }
}
"$bits bit: every character from ! to ~ has a sound"

# .NET programs: word events in order, a long text, and a Stop that is quick.
Add-Type -AssemblyName System.Speech
$net = New-Object System.Speech.Synthesis.SpeechSynthesizer
$net.SelectVoice('Kanti Tiny')
$net.SetOutputToWaveStream((New-Object System.IO.MemoryStream)) # the null output keeps no time
Register-ObjectEvent $net SpeakProgress -SourceIdentifier word
$net.Speak('The kettle has finished. Your tea is ready.')
Start-Sleep -Milliseconds 500
# A console program gets these events on several threads, so sort them by their place in the sound.
$words = @(Get-Event -SourceIdentifier word | ForEach-Object { $_.SourceEventArgs } | Sort-Object AudioPosition)
$text = ($words | ForEach-Object Text) -join '|'
"$bits bit: words $text, at $(($words | ForEach-Object { '{0}/{1}' -f $_.CharacterPosition, [int]$_.AudioPosition.TotalMilliseconds }) -join ' ')"
if ($text -ne 'The|kettle|has|finished.|Your|tea|is|ready.') { throw 'the word events are wrong' }
for ($i = 1; $i -lt $words.Count; $i++) { if ($words[$i].AudioPosition -le $words[$i - 1].AudioPosition) { throw 'the word times go backwards' } }
$long = ($lines -join ' ') * 4
$net.SpeakAsync($long) | Out-Null
$t = [Diagnostics.Stopwatch]::StartNew()
$net.SpeakAsyncCancelAll()
while ($net.State -ne 'Ready' -and $t.ElapsedMilliseconds -lt 5000) { Start-Sleep -Milliseconds 5 }
"$bits bit: stopped a long text after $($t.ElapsedMilliseconds) ms"
if ($t.ElapsedMilliseconds -gt 500) { throw 'Stop is slow' }
"$bits bit: PASS"
