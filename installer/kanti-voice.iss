; Inno Setup script. Built by .github/workflows/test.yml.
[Setup]
AppId={{6B0E5C0B-6C0C-4F0E-9C53-4B414E544901}
AppName=Kanti Tiny voice
AppVersion=1.0.2
AppPublisher=Kanti AI
AppPublisherURL=https://kantiai.com/?utm_source=windows-voice&utm_medium=listing
AppSupportURL=https://github.com/kantiai/kanti-tts-windows/issues
DefaultDirName={autopf}\Kanti Tiny voice
DisableDirPage=yes
DisableProgramGroupPage=yes
LicenseFile=..\LICENSE
OutputDir=..\build
OutputBaseFilename=KantiTinyVoice-1.0.2-setup
PrivilegesRequired=admin
MinVersion=10.0
ArchitecturesInstallIn64BitMode=x64compatible
SolidCompression=yes
WizardStyle=modern
UninstallDisplayName=Kanti Tiny voice
SetupIconFile=kanti.ico

[Files]
Source: "..\build\x64\kanti-voice.dll"; DestDir: "{app}\x64"; Flags: regserver 64bit restartreplace uninsrestartdelete; Check: Is64BitInstallMode
Source: "..\build\x86\kanti-voice.dll"; DestDir: "{app}\x86"; Flags: regserver 32bit restartreplace uninsrestartdelete
Source: "..\LICENSE"; DestDir: "{app}"
Source: "..\NOTICE"; DestDir: "{app}"
Source: "..\CMUDICT-LICENSE"; DestDir: "{app}"
Source: "hear-it.vbs"; DestDir: "{app}"

[Run]
Filename: "{sys}\wscript.exe"; Parameters: """{app}\hear-it.vbs"""; Description: "Hear the voice now"; Flags: postinstall nowait skipifsilent
