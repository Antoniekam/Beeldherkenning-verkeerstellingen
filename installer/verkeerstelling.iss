; Inno Setup-script voor de Windows-installer
#define AppVersion GetEnv("APP_VERSION")
[Setup]
AppId={{6B1B7C0E-5B0E-4E0B-9C59-7C2E3F0A9A11}
AppName=Verkeerstelling
AppVersion={#AppVersion}
DefaultDirName={autopf}\Verkeerstelling
DefaultGroupName=Verkeerstelling
OutputDir=..\dist
OutputBaseFilename=Verkeerstelling-Setup-{#AppVersion}
Compression=lzma2
SolidCompression=yes
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
WizardStyle=modern
SetupIconFile=verkeerstelling.ico
UninstallDisplayIcon={app}\Verkeerstelling.exe
DisableProgramGroupPage=yes
[Languages]
Name: "dutch"; MessagesFile: "compiler:Languages\Dutch.isl"
[Tasks]
Name: "desktopicon"; Description: "Snelkoppeling op het bureaublad"
[Files]
Source: "..\dist\Verkeerstelling\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion
[Icons]
Name: "{group}\Verkeerstelling"; Filename: "{app}\Verkeerstelling.exe"
Name: "{autodesktop}\Verkeerstelling"; Filename: "{app}\Verkeerstelling.exe"; Tasks: desktopicon
[Run]
Filename: "{app}\Verkeerstelling.exe"; Description: "Verkeerstelling starten"; Flags: nowait postinstall skipifsilent
