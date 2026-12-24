#ifndef AppVersion
#define AppVersion "1.0.0"
#endif

[Setup]
AppId={{B0EF91FC-E534-4F86-9211-205BDBA5B565}
AppName=AKAYUKI
AppVersion={#AppVersion}
AppPublisher=AKAYUKI
DefaultDirName={localappdata}\Programs\AKAYUKI
DefaultGroupName=AKAYUKI
PrivilegesRequired=lowest
OutputDir=..\dist
OutputBaseFilename=AKAYUKI-Setup
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
ArchitecturesInstallIn64BitMode=x64
Uninstallable=yes
DisableProgramGroupPage=yes
SetupLogging=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Shortcuts:"

[Files]
Source: "..\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs; \
  Excludes: ".git\*,.github\*,.venv*\*,data\*,bench\*,backups\*,reports\*,pose\*,studio\*,weights\*,tests\*,dist\*,debug\*,assets\*,models\*,setup\build_installer.ps1,launcher_settings.json"
Source: "..\assets\*"; DestDir: "{app}\assets"; Flags: ignoreversion recursesubdirs createallsubdirs uninsneveruninstall; \
  Excludes: "dot_profile.json,game_knowledge.json"
Source: "..\assets\game_knowledge.json"; DestDir: "{app}\assets"; Flags: onlyifdoesntexist uninsneveruninstall
Source: "..\models\*"; DestDir: "{app}\models"; Flags: recursesubdirs createallsubdirs onlyifdoesntexist uninsneveruninstall; \
  Excludes: "anticip_v0_synth*\*,depth_anything\*,active.json"

[Icons]
Name: "{autoprograms}\AKAYUKI"; Filename: "{app}\.venv-live\Scripts\pythonw.exe"; \
  Parameters: """{app}\akayuki.py"""; WorkingDir: "{app}"
Name: "{autodesktop}\AKAYUKI"; Filename: "{app}\.venv-live\Scripts\pythonw.exe"; \
  Parameters: """{app}\akayuki.py"""; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\setup\install.ps1"""; \
  Description: "Install and start AKAYUKI"; Flags: postinstall waituntilterminated runasoriginaluser
