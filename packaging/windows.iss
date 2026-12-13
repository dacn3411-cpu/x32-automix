; Inno Setup script. Built in CI with:  iscc /DAppVersion=0.1.0 packaging\windows.iss
#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif

[Setup]
AppId={{7C1B0B8E-3F2A-4E57-9E0B-5A3D2C6E8F11}
AppName=X32 AutoMix
AppVersion={#AppVersion}
AppPublisher=X32 AutoMix
DefaultDirName={autopf}\X32 AutoMix
DefaultGroupName=X32 AutoMix
DisableProgramGroupPage=yes
OutputDir=..\dist
OutputBaseFilename=X32AutoMix-Setup-{#AppVersion}
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequiredOverridesAllowed=dialog
UninstallDisplayIcon={app}\X32AutoMix.exe

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "..\dist\X32AutoMix\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\X32 AutoMix"; Filename: "{app}\X32AutoMix.exe"
Name: "{group}\{cm:UninstallProgram,X32 AutoMix}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\X32 AutoMix"; Filename: "{app}\X32AutoMix.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\X32AutoMix.exe"; Description: "{cm:LaunchProgram,X32 AutoMix}"; Flags: nowait postinstall skipifsilent
