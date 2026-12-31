# Builds the voice for 64-bit and 32-bit programs, then the installer. Needs Visual Studio with clang and Inno Setup 6.
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property installationPath
foreach ($a in 'x64', 'x86') {
    New-Item -ItemType Directory -Force "build\$a" | Out-Null
    $m = if ($a -eq 'x64') { '-m64' } else { '-m32 -arch:SSE2' }
    $c = "clang-cl $m /nologo /O2 /MT /DNDEBUG /DKANTI_STATIC /DUNICODE /D_UNICODE /D_CRT_SECURE_NO_WARNINGS /D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH -Wno-unused -Wno-deprecated-declarations /clang:-ffp-contract=off /DKT_WEIGHTS=\`"kt_weights.h\`" /Ilib\include /Iengine /Isonic " +
         "src\voice.cpp lib\src\kanti_lib.c engine\kt.c engine\g2p.c sonic\sonic.c /EHsc /LD /Fobuild\$a\ /Febuild\$a\kanti-voice.dll " +
         "/link /DEF:src\voice.def ole32.lib advapi32.lib user32.lib sapi.lib"
    cmd /c "`"$vs\VC\Auxiliary\Build\vcvarsall.bat`" $a >nul && set PATH=C:\Program Files\LLVM\bin;%PATH% && $c"
    if ($LASTEXITCODE) { throw "the $a build failed" }
}
& "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe" /Qp installer\kanti-voice.iss
if ($LASTEXITCODE) { throw 'the installer build failed' }
Get-Item build\*.exe, build\*\*.dll | Format-Table FullName, Length
