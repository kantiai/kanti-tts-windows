# Kanti Tiny voice for Windows

One more voice in every Windows program that can read aloud. Small, English, and it speaks offline.

![One line of PowerShell, and the sentence Windows says](preview.png)

**[Hear it](https://kantiai.com/?utm_source=windows-voice&utm_medium=listing)**: type a sentence and listen in your browser.

## Quick start

1. Download `KantiTinyVoice-1.0.4-setup.exe` from the [latest release](https://github.com/kantiai/kanti-tts-windows/releases/latest) and run it. Windows may warn you, because the file is not signed yet. Choose **More info**, then **Run anyway**.
2. Pick **Kanti Tiny** in your program's voice list.

It works in programs that use the classic Windows voices (SAPI 5): NVDA, Balabolka, e-book readers, language tools, PowerShell, .NET and many games. The voice runs on your computer. There is no account and no network request.

From PowerShell:

```powershell
$v = New-Object -ComObject SAPI.SpVoice
$v.Voice = $v.GetVoices('Name=Kanti Tiny').Item(0)
$v.Speak('Your build is done.')
```

From C#:

```csharp
var s = new System.Speech.Synthesis.SpeechSynthesizer();
s.SelectVoice("Kanti Tiny");
s.Speak("Your build is done.");
```

## What it does

- Works in 64-bit and 32-bit programs.
- Speaks from half speed to four times normal speed and keeps its natural pitch.
- Names every character when a program spells.
- Reports words and sentences, so programs can highlight the text. Word times are close estimates.
- Stops at once.

## What it needs

Windows 10 or 11. English only, one voice.

## Tested

[Every change is installed with the real installer](.github/workflows/test.yml) on Windows Server 2022 and 2025, then used through Windows' own speech system by 64-bit and 32-bit programs: 50 sentences are compared sample for sample, and rate, silence, spelling, word events, Stop and uninstall are checked.

## Build from source

Run `build.ps1` on Windows with Visual Studio (C++ and clang) and Inno Setup 6.

## A voice of your own

Want your own voice in this size, for a product or a game? See [kantiai.com/for-products](https://kantiai.com/for-products/?utm_source=windows-voice&utm_medium=listing).

## Licence

Code and voice are Apache-2.0. The speed control is the [Sonic library](https://github.com/waywardgeek/sonic) by Bill Cox, Apache-2.0. Keep `LICENSE`, `NOTICE` and `CMUDICT-LICENSE` with copies.
