; REVOICE Windows installer (Inno Setup 6). Built by CI:
;   iscc /DVariant=CPU /DSrcDir=out\CPU installer\revoice.iss
#ifndef Variant
  #define Variant "CPU"
#endif
#ifndef SrcDir
  #define SrcDir "..\out\CPU"
#endif

[Setup]
AppName=REVOICE ({#Variant})
AppVersion=0.1.0
AppPublisher=REVOICE Audio
DefaultDirName={commoncf64}\VST3
DirExistsWarning=no
DisableDirPage=no
DisableProgramGroupPage=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=admin
OutputDir=..
OutputBaseFilename=REVOICE-Setup-{#Variant}
Compression=lzma2
SolidCompression=yes
UninstallDisplayName=REVOICE VST3 ({#Variant})

[Files]
Source: "{#SrcDir}\REVOICE.vst3\*"; DestDir: "{app}\REVOICE.vst3"; Flags: recursesubdirs createallsubdirs ignoreversion

[InstallDelete]
Type: filesandordirs; Name: "{app}\REVOICE.vst3"

[Messages]
FinishedLabel=REVOICE.vst3 was installed to [name]. In FL Studio: Options > Manage plugins > Find installed plugins.
